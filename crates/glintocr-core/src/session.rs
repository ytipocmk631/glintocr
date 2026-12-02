use crate::config::{ExecutionProvider, RuntimeConfig};
use crate::error::{OcrError, Result};
use ort::environment::Environment;
use ort::ep::{self, ExecutionProviderDispatch};
use ort::session::{Session, builder::GraphOptimizationLevel};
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

/// Build an optimized ONNX Runtime session configured from `RuntimeConfig`.
pub fn build_session(model_path: &Path, runtime: &RuntimeConfig) -> Result<Session> {
    if !model_path.exists() {
        return Err(OcrError::ModelNotFound(model_path.to_path_buf()));
    }

    let eps = build_execution_providers(runtime);
    let session = Session::builder(global_env(runtime)?)?
        .with_optimization_level(GraphOptimizationLevel::Level3)?
        .with_memory_pattern(false)?
        .with_intra_threads(runtime.intra_threads)?
        .with_inter_threads(runtime.inter_threads)?
        .with_execution_providers(eps)?
        .commit_from_file(model_path)?;

    info!(
        "Loaded {} (provider={:?}, threads={}, arena={})",
        model_path.display(),
        runtime.provider,
        runtime.intra_threads,
        runtime.enable_cpu_mem_arena
    );
    Ok(session)
}

fn build_execution_providers(runtime: &RuntimeConfig) -> Vec<ExecutionProviderDispatch> {
    let cpu = ep::CPU::default()
        .with_arena_allocator(runtime.enable_cpu_mem_arena)
        .build();

    let mut eps = match runtime.provider {
        ExecutionProvider::Cpu => Vec::new(),
        ExecutionProvider::Auto => [
            ExecutionProvider::TensorRt,
            ExecutionProvider::Cuda,
            ExecutionProvider::DirectMl,
            ExecutionProvider::CoreMl,
            ExecutionProvider::OpenVino,
        ]
        .into_iter()
        .filter_map(|p| hardware_ep(p, runtime.device_id))
        .collect(),
        requested => match hardware_ep(requested, runtime.device_id) {
            Some(hw) => vec![hw],
            None => {
                warn!(
                    "{requested:?} requested but compiled without its feature; falling back to CPU"
                );
                Vec::new()
            }
        },
    };
    eps.push(cpu);
    eps
}

#[allow(unused_variables)]
fn hardware_ep(provider: ExecutionProvider, device_id: i32) -> Option<ExecutionProviderDispatch> {
    match provider {
        #[cfg(feature = "directml")]
        ExecutionProvider::DirectMl => {
            Some(ep::DirectML::default().with_device_id(device_id).build())
        }
        #[cfg(feature = "cuda")]
        ExecutionProvider::Cuda => Some(ep::CUDA::default().with_device_id(device_id).build()),
        #[cfg(feature = "tensorrt")]
        ExecutionProvider::TensorRt => {
            Some(ep::TensorRT::default().with_device_id(device_id).build())
        }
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
