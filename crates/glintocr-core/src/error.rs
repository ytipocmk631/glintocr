use std::path::PathBuf;
use thiserror::Error;

pub type Result<T> = std::result::Result<T, OcrError>;

#[derive(Debug, Error)]
pub enum OcrError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("Image decoding/processing error: {0}")]
    Image(#[from] image::ImageError),

    #[error("ONNX Runtime error: {0}")]
    Ort(String),

    #[error("HTTP download error: {0}")]
    Http(#[from] reqwest::Error),

    #[error("Model checksum mismatch for {path}: expected {expected}, got {actual}")]
    ChecksumMismatch {
        path: PathBuf,
        expected: String,
        actual: String,
    },

    #[error("Model file not found: {0}")]
    ModelNotFound(PathBuf),

    #[error(
        "Missing character dictionary: model has no embedded 'character' metadata and no dict path was provided"
    )]
    MissingDictionary,

    #[error("Invalid image dimensions: {width}x{height}")]
    InvalidImageDimensions { width: u32, height: u32 },

    #[error("Invalid configuration: {0}")]
    InvalidConfig(String),

    #[error("Inference output error: {0}")]
    InferenceOutput(String),
}

impl<R> From<ort::Error<R>> for OcrError {
    fn from(err: ort::Error<R>) -> Self {
        Self::Ort(err.to_string())
    }
}
