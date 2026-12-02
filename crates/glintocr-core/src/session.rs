#[cfg(feature = "cuda")]
use crate::config::CudnnConvAlgoSearch;
use crate::config::{CpuMemoryMode, ExecutionProvider, RuntimeConfig};
use crate::error::{OcrError, Result};
use ort::environment::Environment;
use ort::ep::{self, ExecutionProviderDispatch};
use ort::session::{
    RunOptions, Session, SessionInputs, SessionOutputs, builder::GraphOptimizationLevel,
};
use std::path::Path;
#[cfg(feature = "load-dynamic")]
use std::path::PathBuf;
use std::sync::OnceLock;
use tracing::{info, warn};

static ORT_ENV: OnceLock<Environment> = OnceLock::new();

#[cfg(feature = "load-dynamic")]
const DEFAULT_ORT_DYLIB: &str = if cfg!(target_os = "windows") {
    "onnxruntime.dll"
} else if cfg!(target_os = "macos") {
    "libonnxruntime.dylib"
} else {
    "libonnxruntime.so"
};

/// ONNX Runtime session bundled with its verified active execution provider and optional run options.
pub struct ManagedSession {
    session: Session,
    active_provider: &'static str,
    run_options: Option<RunOptions>,
}

impl ManagedSession {
    pub fn session(&self) -> &Session {
        &self.session
    }

    pub fn into_session(self) -> Session {
        self.session
    }

    pub fn active_provider(&self) -> &'static str {
        self.active_provider
    }

    pub fn run<'s, 'i, 'v: 'i, const N: usize>(
        &'s mut self,
        inputs: impl Into<SessionInputs<'i, 'v, N>>,
    ) -> Result<SessionOutputs<'s>> {
        if let Some(opts) = &self.run_options {
            Ok(self.session.run_with_options(inputs, opts)?)
        } else {
            Ok(self.session.run(inputs)?)
        }
    }
}

#[cfg(feature = "load-dynamic")]
fn resolve_ort_dylib(runtime: &RuntimeConfig) -> PathBuf {
    if let Some(p) = &runtime.ort_dylib_path {
        return p.clone();
    }
    if let Ok(env_path) = std::env::var("ORT_DYLIB_PATH")
        && !env_path.trim().is_empty()
    {
        return PathBuf::from(env_path);
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        let sibling = dir.join(DEFAULT_ORT_DYLIB);
        if sibling.exists() {
            return sibling;
        }
    }
    PathBuf::from(DEFAULT_ORT_DYLIB)
}

fn global_env(runtime: &RuntimeConfig) -> Result<&'static Environment> {
    if let Some(env) = ORT_ENV.get() {
        return Ok(env);
    }
    #[cfg(feature = "load-dynamic")]
    let env = {
        let dylib = resolve_ort_dylib(runtime);
        info!("Loading ONNX Runtime dynamically from {}", dylib.display());
        ort::init_from(&dylib)
            .map_err(|e| {
                OcrError::Ort(format!(
                    "Failed to load ONNX Runtime ({}): {e}",
                    dylib.display()
                ))
            })?
            .with_name("glintocr")
            .build()?
    };
    #[cfg(not(feature = "load-dynamic"))]
    let env = {
        let _ = runtime;
        ort::init().with_name("glintocr").build()?
    };

    let _ = ORT_ENV.set(env);
    Ok(ORT_ENV.get().expect("ORT environment initialized"))
}

struct CpuSessionPolicy {
    cpu_arena: bool,
    memory_pattern: bool,
    disable_spinning: bool,
    shrink_cpu_arena: bool,
}

fn resolve_cpu_policy(runtime: &RuntimeConfig) -> CpuSessionPolicy {
    match runtime.cpu_memory_mode {
        Some(CpuMemoryMode::Balanced) => CpuSessionPolicy {
            cpu_arena: true,
            memory_pattern: false,
            disable_spinning: true,
            shrink_cpu_arena: true,
        },
        Some(CpuMemoryMode::Low) => CpuSessionPolicy {
            cpu_arena: false,
            memory_pattern: true,
            disable_spinning: true,
            shrink_cpu_arena: false,
        },
        Some(CpuMemoryMode::Default) => CpuSessionPolicy {
            cpu_arena: true,
            memory_pattern: false,
            disable_spinning: false,
            shrink_cpu_arena: false,
        },
        None => CpuSessionPolicy {
            cpu_arena: runtime.enable_cpu_mem_arena,
            memory_pattern: false,
            disable_spinning: false,
            shrink_cpu_arena: false,
        },
    }
}

/// Build an optimized ONNX Runtime session configured from `RuntimeConfig`.
pub fn build_session(model_path: &Path, runtime: &RuntimeConfig) -> Result<Session> {
    Ok(build_managed_session(model_path, runtime)?.into_session())
}

/// Build a `ManagedSession` that tracks the actual registered execution provider
/// and holds any per-run options (such as `memory.enable_memory_arena_shrinkage`).
pub fn build_managed_session(model_path: &Path, runtime: &RuntimeConfig) -> Result<ManagedSession> {
    if !model_path.exists() {
        return Err(OcrError::ModelNotFound(model_path.to_path_buf()));
    }

    let policy = resolve_cpu_policy(runtime);
    let mut builder = Session::builder(global_env(runtime)?)?
        .with_optimization_level(GraphOptimizationLevel::Level3)?
        .with_memory_pattern(policy.memory_pattern)?
        .with_intra_threads(runtime.intra_threads)?
        .with_inter_threads(runtime.inter_threads)?;

    if policy.disable_spinning {
        builder = builder.with_config_entry("session.intra_op.allow_spinning", "0")?;
    }

    let mut active_provider: Option<&'static str> = None;
    match runtime.provider {
        ExecutionProvider::Cpu => {}
        ExecutionProvider::Auto => {
            for candidate in [
                ExecutionProvider::TensorRt,
                ExecutionProvider::Cuda,
                ExecutionProvider::DirectMl,
                ExecutionProvider::CoreMl,
                ExecutionProvider::OpenVino,
            ] {
                if let Some(ep) = hardware_ep(candidate, runtime) {
                    match ep.register(&mut builder) {
                        Ok(()) => {
                            let name = ep.name();
                            if active_provider.is_none() {
                                active_provider = Some(name);
                            }
                            // If TensorRT succeeds, allow CUDA as secondary fallback; otherwise stop probing.
                            if candidate != ExecutionProvider::TensorRt {
                                break;
                            }
                        }
                        Err(err) => {
                            warn!("Auto provider probe skipped {}: {err}", ep.name());
                        }
                    }
                }
            }
        }
        requested => match hardware_ep(requested, runtime) {
            Some(ep) => match ep.register(&mut builder) {
                Ok(()) => {
                    active_provider = Some(ep.name());
                }
                Err(err) => {
                    warn!(
                        "Failed to register {}: {err}; falling back to CPUExecutionProvider",
                        ep.name()
                    );
                }
            },
            None => {
                warn!(
                    "{requested:?} requested but compiled without its feature; falling back to CPUExecutionProvider"
                );
            }
        },
    }

    let cpu = ep::CPU::default()
        .with_arena_allocator(policy.cpu_arena)
        .build();
    cpu.register(&mut builder)?;
    let active_provider = active_provider.unwrap_or_else(|| cpu.name());

    let session = builder.commit_from_file(model_path)?;

    let run_options = if policy.shrink_cpu_arena {
        let mut opts = RunOptions::new()?;
        opts.set("memory.enable_memory_arena_shrinkage", "cpu:0")?;
        Some(opts)
    } else {
        None
    };

    info!(
        "Loaded {} (requested={:?}, active={}, threads={}, cpu_arena={}, mem_pattern={}, mem_mode={:?})",
        model_path.display(),
        runtime.provider,
        active_provider,
        runtime.intra_threads,
        policy.cpu_arena,
        policy.memory_pattern,
        runtime.cpu_memory_mode
    );

    Ok(ManagedSession {
        session,
        active_provider,
        run_options,
    })
}

#[allow(unused_variables)]
fn hardware_ep(
    provider: ExecutionProvider,
    runtime: &RuntimeConfig,
) -> Option<ExecutionProviderDispatch> {
    match provider {
        #[cfg(feature = "directml")]
        ExecutionProvider::DirectMl => Some(
            ep::DirectML::default()
                .with_device_id(runtime.device_id)
                .build(),
        ),
        #[cfg(feature = "cuda")]
        ExecutionProvider::Cuda => {
            let mut cuda = ep::CUDA::default().with_device_id(runtime.device_id);
            if let Some(algo) = runtime.cudnn_conv_algo_search {
                let search = match algo {
                    CudnnConvAlgoSearch::Default => ep::cuda::ConvAlgorithmSearch::Default,
                    CudnnConvAlgoSearch::Exhaustive => ep::cuda::ConvAlgorithmSearch::Exhaustive,
                    CudnnConvAlgoSearch::Heuristic => ep::cuda::ConvAlgorithmSearch::Heuristic,
                };
                cuda = cuda.with_conv_algorithm_search(search);
            }
            if let Some(max_ws) = runtime.cudnn_conv_use_max_workspace {
                cuda = cuda.with_conv_max_workspace(max_ws);
            }
            Some(cuda.build())
        }
        #[cfg(feature = "tensorrt")]
        ExecutionProvider::TensorRt => Some(
            ep::TensorRT::default()
                .with_device_id(runtime.device_id)
                .build(),
        ),
        #[cfg(feature = "openvino")]
        ExecutionProvider::OpenVino => Some(ep::OpenVINO::default().build()),
        #[cfg(feature = "coreml")]
        ExecutionProvider::CoreMl => Some(ep::CoreML::default().build()),
        _ => None,
    }
}

/// Extract embedded character list from ONNX custom metadata (`"character"`).
pub fn read_embedded_characters(session: &Session) -> Option<Vec<String>> {
    let raw = session.metadata().ok()?.custom("character")?;
    let chars: Vec<String> = raw
        .lines()
        .map(|l| l.trim_end_matches('\r').to_string())
        .collect();
    (!chars.is_empty()).then_some(chars)
}

/// Inspect the primary 4D input tensor `[N, C, H, W]` and return statically-known `(H, W)`.
pub fn detect_input_hw(session: &Session) -> (Option<u32>, Option<u32>) {
    let Some(input) = session.inputs().first() else {
        return (None, None);
    };
    let Some(shape) = input.dtype().tensor_shape() else {
        return (None, None);
    };
    if shape.len() != 4 {
        return (None, None);
    }
    let h = u32::try_from(shape[2]).ok().filter(|&v| v > 0);
    let w = u32::try_from(shape[3]).ok().filter(|&v| v > 0);
    (h, w)
}
