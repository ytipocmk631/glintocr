mod server;

use anyhow::Result;
use clap::{Args, Parser, Subcommand, ValueEnum};
use glintocr_core::{
    ClsModelKind, CustomModelRegistry, ExecutionProvider, GlintOCR, LayoutMode, ModelPreset,
    OcrConfig, OcrTimings, download_preset, draw_ocr_boxes, resolve_cache_dir,
};
use image::RgbImage;
use std::path::{Path, PathBuf};
use tracing_subscriber::EnvFilter;

#[derive(Parser)]
#[command(
    name = "glintocr",
    version,
    about = "Ultra-fast zero-Python Rust OCR engine powered by PP-OCRv6 / PP-OCRv5 + ONNX Runtime"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

/// Shared engine options flattened into `ocr`, `serve`, `bench`, and `models download`.
#[derive(Args, Clone)]
struct EngineArgs {
    /// Built-in preset (ppocrv6-tiny/small/medium, ppocrv5-mobile/server) or custom name in models.toml
    #[arg(long, default_value = "ppocrv6-small")]
    preset: String,

    /// Path to custom models.toml registry (auto-loads ./models.toml or <cache_dir>/models.toml if present)
    #[arg(long)]
    models_config: Option<PathBuf>,

    /// Enable 0/180-degree textline orientation classifier
    #[arg(long)]
    cls: bool,

    /// Execution provider: cpu, auto, directml, cuda, openvino, coreml, tensorrt
    #[arg(long, default_value = "cpu")]
    provider: String,

    /// ONNX Runtime intra-op threads
    #[arg(long)]
    threads: Option<usize>,

    /// Enable CPU memory arena (faster repeated runs, higher peak RSS)
    #[arg(long)]
    arena: bool,

    /// Custom path to ONNX Runtime shared library (when built with `--features load-dynamic`)
    #[arg(long, env = "ORT_DYLIB_PATH")]
    ort_lib: Option<PathBuf>,

    /// Custom model cache directory
    #[arg(long)]
    cache_dir: Option<PathBuf>,

    /// Prefer HuggingFace mirror over ModelScope
    #[arg(long)]
    hf: bool,

    /// Custom local ONNX model / dict overrides (work across ocr, serve, and bench)
    #[arg(long)]
    det_model: Option<PathBuf>,
    #[arg(long)]
    rec_model: Option<PathBuf>,
    #[arg(long)]
    cls_model: Option<PathBuf>,
    #[arg(long)]
    dict: Option<PathBuf>,
}

impl EngineArgs {
    fn to_config(&self) -> Result<OcrConfig> {
        let provider: ExecutionProvider = self.provider.parse().map_err(anyhow::Error::msg)?;
        let mut cfg = OcrConfig::default()
            .with_cls(self.cls || self.cls_model.is_some())
            .with_provider(provider)
            .with_cpu_arena(self.arena);
        if let Some(t) = self.threads {
            cfg = cfg.with_threads(t);
        }
        if let Some(lib) = &self.ort_lib {
            cfg = cfg.with_ort_dylib(lib);
        }
        if let Some(dir) = &self.cache_dir {
            cfg = cfg.with_cache_dir(dir);
        }
        cfg.runtime.use_huggingface_mirror = self.hf;

        // Check custom models.toml first; fall back to built-in presets.
        let registry = CustomModelRegistry::load(self.models_config.as_deref(), &cfg.runtime)?;
        if !registry.apply_entry(&self.preset, &mut cfg)? {
            cfg.preset = self.preset.parse().map_err(anyhow::Error::msg)?;
        }

        // Explicit CLI overrides always win.
        if let Some(p) = &self.det_model {
            cfg.det.model_path = Some(p.clone());
        }
        if let Some(p) = &self.rec_model {
            cfg.rec.model_path = Some(p.clone());
        }
        if let Some(p) = &self.cls_model {
            cfg.cls.model_path = Some(p.clone());
            cfg.cls.enabled = true;
        }
        if let Some(p) = &self.dict {
            cfg.rec.dict_path = Some(p.clone());
        }
        Ok(cfg)
    }
}

#[derive(Subcommand)]
enum Commands {
    /// Run OCR on one or more image files
    Ocr {
        #[arg(required = true)]
        images: Vec<PathBuf>,

        #[command(flatten)]
        engine: EngineArgs,

        #[arg(long, value_enum, default_value_t = OutputFormat::Pretty)]
        format: OutputFormat,

        /// Text layout reconstruction mode: raw, line, para, layout
        #[arg(short = 'M', long, default_value = "raw")]
        mode: String,

        /// Save box visualization image
        #[arg(long)]
        vis: Option<PathBuf>,
    },

    /// Start high-concurrency HTTP API server + Web Playground
    Serve {
        #[arg(long, default_value = "127.0.0.1")]
        host: String,

        #[arg(long, default_value_t = 5005)]
        port: u16,

        /// Number of parallel OCR engine worker threads
        #[arg(long, default_value_t = 2)]
        workers: usize,

        #[command(flatten)]
        engine: EngineArgs,
    },

    /// Download or list built-in and custom models
    Models {
        #[command(subcommand)]
        action: ModelAction,
    },

    /// Run repeated inference micro-benchmark on an image
    Bench {
        image: PathBuf,

        #[command(flatten)]
        engine: EngineArgs,

        #[arg(long, default_value_t = 3)]
        warmup: usize,

        #[arg(long, default_value_t = 20)]
        runs: usize,
    },
}

#[derive(Subcommand)]
enum ModelAction {
    /// Pre-download and SHA256-verify models for a preset (built-in or models.toml)
    Download {
        #[command(flatten)]
        engine: Box<EngineArgs>,
    },
    /// Show built-in presets, custom models.toml entries, and cache directory
    List {
        #[arg(long)]
        cache_dir: Option<PathBuf>,
        #[arg(long)]
        models_config: Option<PathBuf>,
    },
}

#[derive(Clone, Copy, ValueEnum)]
enum OutputFormat {
    Pretty,
    Text,
    Json,
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .with_target(false)
        .init();

    match Cli::parse().command {
        Commands::Ocr {
            images,
            engine,
            format,
            mode,
            vis,
        } => {
            let layout_mode: LayoutMode = mode.parse().map_err(anyhow::Error::msg)?;
            let mut ocr = GlintOCR::new(engine.to_config()?)?;
            for img_path in &images {
                let rgb = load_rgb(img_path)?;
                let res = ocr.ocr_rgb(&rgb)?;
                if let Some(vis_path) = &vis {
                    draw_ocr_boxes(&rgb, &res.lines).save(vis_path)?;
                }
                match format {
                    OutputFormat::Json => println!("{}", serde_json::to_string_pretty(&res)?),
                    OutputFormat::Text => println!("{}", res.format_text(layout_mode)),
                    OutputFormat::Pretty => {
                        println!(
                            "=== {} ({}x{}, {} lines, {:.2} ms) ===",
                            img_path.display(),
                            res.image_width,
                            res.image_height,
                            res.lines.len(),
                            res.timings.total_ms
                        );
                        if layout_mode == LayoutMode::Raw {
                            for line in &res.lines {
                                println!("  [{:5.1}%] {}", line.confidence * 100.0, line.text);
                            }
                        } else {
                            println!("{}", res.format_text(layout_mode));
                        }
                        println!("  Timings: {}", format_timings(&res.timings));
                    }
                }
            }
        }
        Commands::Serve {
            host,
            port,
            workers,
            engine,
        } => {
            let label = engine.preset.clone();
            server::run_server(host, port, workers, label, engine.to_config()?).await?;
        }
        Commands::Models { action } => match action {
            ModelAction::Download { engine } => {
                let cfg = engine.to_config()?;
                if let (Some(det), Some(rec)) = (&cfg.det.model_path, &cfg.rec.model_path) {
                    println!("Custom preset: {}", engine.preset);
                    println!("Det          : {}", det.display());
                    println!("Rec          : {}", rec.display());
                    if let Some(c) = &cfg.cls.model_path {
                        println!("Cls          : {}", c.display());
                    }
                } else {
                    let (det, rec, cls) = download_preset(
                        cfg.preset,
                        cfg.cls.enabled,
                        ClsModelKind::MobileV2,
                        &cfg.runtime,
                    )?;
                    println!("Preset : {}", cfg.preset);
                    println!("Det    : {}", det.display());
                    println!("Rec    : {}", rec.display());
                    if let Some(c) = cls {
                        println!("Cls    : {}", c.display());
                    }
                }
            }
            ModelAction::List {
                cache_dir,
                models_config,
            } => {
                let mut cfg = OcrConfig::default();
                cfg.runtime.cache_dir = cache_dir;
                println!(
                    "Cache directory: {}",
                    resolve_cache_dir(&cfg.runtime).display()
                );
                println!("Built-in presets:");
                for p in ModelPreset::ALL {
                    println!("  - {p}");
                }
                let reg = CustomModelRegistry::load(models_config.as_deref(), &cfg.runtime)?;
                if !reg.models.is_empty() {
                    println!("Custom models (models.toml):");
                    for name in reg.models.keys() {
                        println!("  - {name}");
                    }
                }
            }
        },
        Commands::Bench {
            image,
            engine,
            warmup,
            runs,
        } => {
            let mut ocr = GlintOCR::new(engine.to_config()?)?;
            let rgb = load_rgb(&image)?;
            for _ in 0..warmup {
                let _ = ocr.ocr_rgb(&rgb)?;
            }

            let mut totals = Vec::with_capacity(runs);
            let mut last = None;
            for _ in 0..runs.max(1) {
                let res = ocr.ocr_rgb(&rgb)?;
                totals.push(res.timings.total_ms);
                last = Some(res);
            }
            totals.sort_by(f64::total_cmp);

            let mean = totals.iter().sum::<f64>() / totals.len() as f64;
            let p50 = totals[totals.len() / 2];
            let p95 = totals[((totals.len() as f64 * 0.95) as usize).min(totals.len() - 1)];

            println!(
                "Benchmark [{}] on {} ({}x{}, {} lines, {} runs):",
                engine.preset,
                image.display(),
                rgb.width(),
                rgb.height(),
                last.as_ref().map_or(0, |r| r.lines.len()),
                totals.len()
            );
            println!("  Mean : {mean:.2} ms ({:.2} FPS)", 1000.0 / mean);
            println!("  Min  : {:.2} ms", totals[0]);
            println!("  P50  : {p50:.2} ms");
            println!("  P95  : {p95:.2} ms");
            println!("  Max  : {:.2} ms", totals[totals.len() - 1]);
            if let Some(res) = last {
                println!("  Last : {}", format_timings(&res.timings));
            }
        }
    }
    Ok(())
}

fn load_rgb(path: &Path) -> Result<RgbImage> {
    Ok(image::ImageReader::open(path)?
        .with_guessed_format()?
        .decode()?
        .into_rgb8())
}

fn format_timings(t: &OcrTimings) -> String {
    format!(
        "det_pre={:.1}ms det_inf={:.1}ms det_post={:.1}ms crop={:.1}ms cls={:.1}ms rec_pre={:.1}ms rec_inf={:.1}ms rec_dec={:.1}ms",
        t.det_preprocess_ms,
        t.det_infer_ms,
        t.det_postprocess_ms,
        t.crop_ms,
        t.cls_ms,
        t.rec_preprocess_ms,
        t.rec_infer_ms,
        t.rec_decode_ms
    )
}
