use crate::layout::{LayoutMode, format_lines};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Built-in model presets covering PP-OCRv6 and PP-OCRv5.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ModelPreset {
    PpOcrV6Tiny,
    #[default]
    PpOcrV6Small,
    PpOcrV6Medium,
    PpOcrV5Mobile,
    PpOcrV5Server,
}

impl ModelPreset {
    pub const ALL: [Self; 5] = [
        Self::PpOcrV6Tiny,
        Self::PpOcrV6Small,
        Self::PpOcrV6Medium,
        Self::PpOcrV5Mobile,
        Self::PpOcrV5Server,
    ];
}

impl std::fmt::Display for ModelPreset {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let name = match self {
            Self::PpOcrV6Tiny => "ppocrv6-tiny",
            Self::PpOcrV6Small => "ppocrv6-small",
            Self::PpOcrV6Medium => "ppocrv6-medium",
            Self::PpOcrV5Mobile => "ppocrv5-mobile",
            Self::PpOcrV5Server => "ppocrv5-server",
        };
        f.write_str(name)
    }
}

impl std::str::FromStr for ModelPreset {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "ppocrv6-tiny" | "v6-tiny" | "tiny" => Ok(Self::PpOcrV6Tiny),
            "ppocrv6-small" | "v6-small" | "ppocrv6" | "v6" | "small" => Ok(Self::PpOcrV6Small),
            "ppocrv6-medium" | "v6-medium" | "medium" => Ok(Self::PpOcrV6Medium),
            "ppocrv5-mobile" | "v5-mobile" | "ppocrv5" | "v5" | "mobile" => Ok(Self::PpOcrV5Mobile),
            "ppocrv5-server" | "v5-server" | "server" => Ok(Self::PpOcrV5Server),
            other => Err(format!(
                "Unknown preset '{other}'. Valid: ppocrv6-tiny, ppocrv6-small, ppocrv6-medium, ppocrv5-mobile, ppocrv5-server"
            )),
        }
    }
}

/// Hardware execution provider selection.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ExecutionProvider {
    Auto,
    #[default]
    Cpu,
    DirectMl,
    Cuda,
    OpenVino,
    CoreMl,
    TensorRt,
}

impl std::str::FromStr for ExecutionProvider {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "cpu" => Ok(Self::Cpu),
            "dml" | "directml" => Ok(Self::DirectMl),
            "cuda" | "gpu" => Ok(Self::Cuda),
            "openvino" => Ok(Self::OpenVino),
            "coreml" => Ok(Self::CoreMl),
            "tensorrt" | "trt" => Ok(Self::TensorRt),
            other => Err(format!(
                "Unknown provider '{other}'. Valid: auto, cpu, directml, cuda, openvino, coreml, tensorrt"
            )),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LimitType {
    Min,
    Max,
}

impl std::str::FromStr for LimitType {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "min" => Ok(Self::Min),
            "max" => Ok(Self::Max),
            other => Err(format!("Unknown det_limit_type '{other}'. Valid: min, max")),
        }
    }
}

/// CPU memory & thread-spinning strategy for ONNX Runtime sessions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CpuMemoryMode {
    /// CPU arena enabled, memory pattern disabled, spin-wait off, per-run arena shrinkage (`cpu:0`).
    Balanced,
    /// CPU arena disabled, memory pattern enabled, spin-wait off (lowest RSS for small CPU nodes).
    Low,
    /// CPU arena enabled with default spin-wait (maximum CPU throughput).
    Default,
}

impl std::str::FromStr for CpuMemoryMode {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "balanced" => Ok(Self::Balanced),
            "low" => Ok(Self::Low),
            "default" => Ok(Self::Default),
            other => Err(format!(
                "Unknown cpu_memory_mode '{other}'. Valid: balanced, low, default"
            )),
        }
    }
}

/// cuDNN convolution algorithm search strategy for CUDA Execution Provider.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum CudnnConvAlgoSearch {
    Default,
    Exhaustive,
    Heuristic,
}

impl std::str::FromStr for CudnnConvAlgoSearch {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.trim().to_ascii_uppercase().as_str() {
            "DEFAULT" => Ok(Self::Default),
            "EXHAUSTIVE" => Ok(Self::Exhaustive),
            "HEURISTIC" => Ok(Self::Heuristic),
            other => Err(format!(
                "Unknown cudnn_conv_algo_search '{other}'. Valid: DEFAULT, EXHAUSTIVE, HEURISTIC"
            )),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ScoreMode {
    Fast,
    Slow,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ClsModelKind {
    /// Classic ch_ppocr_mobile_v2.0_cls_mobile ([3, 48, 192], center-crops long lines)
    MobileV2,
    /// PP-LCNet_x0_25_textline_ori ([3, 80, 160], squeezes full line)
    PpLcNet,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetConfig {
    pub model_path: Option<PathBuf>,
    pub limit_side_len: u32,
    pub limit_type: LimitType,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    pub thresh: f32,
    pub box_thresh: f32,
    pub max_candidates: usize,
    pub unclip_ratio: f32,
    pub use_dilation: bool,
    pub score_mode: ScoreMode,
    pub min_size: f32,
}

impl Default for DetConfig {
    fn default() -> Self {
        Self {
            model_path: None,
            limit_side_len: 736,
            limit_type: LimitType::Min,
            mean: [0.5; 3],
            std: [0.5; 3],
            thresh: 0.3,
            box_thresh: 0.5,
            max_candidates: 1000,
            unclip_ratio: 1.6,
            use_dilation: true,
            score_mode: ScoreMode::Fast,
            min_size: 3.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClsConfig {
    pub enabled: bool,
    pub model_path: Option<PathBuf>,
    pub kind: ClsModelKind,
    pub batch_size: usize,
    pub thresh: f32,
}

impl Default for ClsConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            model_path: None,
            kind: ClsModelKind::MobileV2,
            batch_size: 6,
            thresh: 0.9,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecConfig {
    pub model_path: Option<PathBuf>,
    pub dict_path: Option<PathBuf>,
    pub img_height: u32,
    pub img_width: u32,
    pub batch_size: usize,
    /// Tracks whether `batch_size` was explicitly requested by the caller (prevents GPU default override).
    #[serde(default)]
    pub explicit_batch_size: bool,
    pub score_thresh: f32,
}

impl Default for RecConfig {
    fn default() -> Self {
        Self {
            model_path: None,
            dict_path: None,
            img_height: 48,
            img_width: 320,
            batch_size: 6,
            explicit_batch_size: false,
            score_thresh: 0.5,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RuntimeConfig {
    pub provider: ExecutionProvider,
    pub device_id: i32,
    pub intra_threads: usize,
    pub inter_threads: usize,
    /// `false` saves ~30% peak RSS on dynamic-shape workloads; `true` maximizes throughput.
    /// Ignored when `cpu_memory_mode` is explicitly set.
    pub enable_cpu_mem_arena: bool,
    /// Optional high-level CPU memory/spinning strategy (`balanced`, `low`, `default`).
    #[serde(default)]
    pub cpu_memory_mode: Option<CpuMemoryMode>,
    /// Optional cuDNN convolution algorithm search strategy for CUDA EP.
    #[serde(default)]
    pub cudnn_conv_algo_search: Option<CudnnConvAlgoSearch>,
    /// Optional cuDNN max workspace flag for CUDA EP.
    #[serde(default)]
    pub cudnn_conv_use_max_workspace: Option<bool>,
    /// Optional path to `onnxruntime.dll` / `libonnxruntime.so` / `libonnxruntime.dylib` (used with `load-dynamic`).
    pub ort_dylib_path: Option<PathBuf>,
    pub cache_dir: Option<PathBuf>,
    pub auto_download: bool,
    pub use_huggingface_mirror: bool,
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        let cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        Self {
            provider: ExecutionProvider::Cpu,
            device_id: 0,
            intra_threads: cores.min(8),
            inter_threads: 1,
            enable_cpu_mem_arena: false,
            cpu_memory_mode: None,
            cudnn_conv_algo_search: None,
            cudnn_conv_use_max_workspace: None,
            ort_dylib_path: None,
            cache_dir: None,
            auto_download: true,
            use_huggingface_mirror: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OcrConfig {
    pub preset: ModelPreset,
    pub det: DetConfig,
    pub cls: ClsConfig,
    pub rec: RecConfig,
    pub runtime: RuntimeConfig,
    /// Downscale input images whose longest side exceeds this limit (0 = disabled).
    pub max_side_len: u32,
}

impl Default for OcrConfig {
    fn default() -> Self {
        Self::from_preset(ModelPreset::default())
    }
}

impl OcrConfig {
    pub fn from_preset(preset: ModelPreset) -> Self {
        Self {
            preset,
            det: DetConfig::default(),
            cls: ClsConfig::default(),
            rec: RecConfig::default(),
            runtime: RuntimeConfig::default(),
            max_side_len: 2000,
        }
    }

    pub fn with_cls(mut self, enabled: bool) -> Self {
        self.cls.enabled = enabled;
        self
    }

    pub fn with_provider(mut self, provider: ExecutionProvider) -> Self {
        self.runtime.provider = provider;
        self
    }

    pub fn with_threads(mut self, intra_threads: usize) -> Self {
        self.runtime.intra_threads = intra_threads;
        self
    }

    pub fn with_cache_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.runtime.cache_dir = Some(dir.into());
        self
    }

    pub fn with_cpu_arena(mut self, enabled: bool) -> Self {
        self.runtime.enable_cpu_mem_arena = enabled;
        self
    }

    pub fn with_ort_dylib(mut self, path: impl Into<PathBuf>) -> Self {
        self.runtime.ort_dylib_path = Some(path.into());
        self
    }
}

/// 4-point clockwise polygon: `[top_left, top_right, bottom_right, bottom_left]`.
pub type Quad = [[f32; 2]; 4];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TextLine {
    pub text: String,
    pub confidence: f32,
    pub bbox: Quad,
    pub det_score: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub angle: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub angle_score: Option<f32>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct OcrTimings {
    pub det_preprocess_ms: f64,
    pub det_infer_ms: f64,
    pub det_postprocess_ms: f64,
    pub crop_ms: f64,
    pub cls_ms: f64,
    pub rec_preprocess_ms: f64,
    pub rec_infer_ms: f64,
    pub rec_decode_ms: f64,
    pub total_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OcrResult {
    pub lines: Vec<TextLine>,
    pub image_width: u32,
    pub image_height: u32,
    pub timings: OcrTimings,
}

impl OcrResult {
    pub fn full_text(&self) -> String {
        self.format_text(LayoutMode::Raw)
    }

    pub fn format_text(&self, mode: LayoutMode) -> String {
        format_lines(&self.lines, mode)
    }
}
