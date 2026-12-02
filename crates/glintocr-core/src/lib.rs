pub mod cls;
pub mod config;
pub mod det;
pub mod error;
pub mod geometry;
pub mod image_ops;
pub mod layout;
pub mod model_hub;
pub mod pipeline;
pub mod rec;
pub mod session;

pub use config::{
    ClsConfig, ClsModelKind, CpuMemoryMode, CudnnConvAlgoSearch, DetConfig, ExecutionProvider,
    LimitType, ModelPreset, OcrConfig, OcrResult, OcrTimings, Quad, RecConfig, RuntimeConfig,
    ScoreMode, TextLine,
};
pub use error::{OcrError, Result};
pub use image_ops::draw_ocr_boxes;
pub use layout::{LayoutMode, format_lines};
pub use model_hub::{CustomModelEntry, CustomModelRegistry, download_preset, resolve_cache_dir};
pub use pipeline::GlintOCR;
