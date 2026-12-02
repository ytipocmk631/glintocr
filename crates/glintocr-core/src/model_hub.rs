use crate::config::{ClsModelKind, ModelPreset, OcrConfig, RuntimeConfig};
use crate::error::{OcrError, Result};
use directories::ProjectDirs;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use tracing::{info, warn};

const MODELSCOPE_BASE: &str = "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0";
const HUGGINGFACE_BASE: &str = "https://huggingface.co/DjB314/RapidOCR/resolve/main/v3.10.0";

#[derive(Debug, Clone)]
pub struct ModelArtifact {
    pub name: &'static str,
    pub rel_path: &'static str,
    pub sha256: Option<&'static str>,
}

impl ModelArtifact {
    pub fn primary_url(&self, use_hf: bool) -> String {
        let base = if use_hf {
            HUGGINGFACE_BASE
        } else {
            MODELSCOPE_BASE
        };
        format!("{base}/{}", self.rel_path)
    }

    pub fn fallback_url(&self, use_hf: bool) -> String {
        let base = if use_hf {
            MODELSCOPE_BASE
        } else {
            HUGGINGFACE_BASE
        };
        format!("{base}/{}", self.rel_path)
    }
}

/// Optional user-defined model registry loaded from `models.toml`.
#[derive(Debug, Default, Deserialize)]
pub struct CustomModelRegistry {
    #[serde(default)]
    pub models: BTreeMap<String, CustomModelEntry>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CustomModelEntry {
    /// Local path or HTTP(S) URL for detection ONNX model.
    pub det: String,
    /// Local path or HTTP(S) URL for recognition ONNX model.
    pub rec: String,
    /// Optional local path or HTTP(S) URL for orientation classifier ONNX model.
    pub cls: Option<String>,
    /// Optional local path or HTTP(S) URL for character dictionary file.
    pub dict: Option<String>,
    pub det_sha256: Option<String>,
    pub rec_sha256: Option<String>,
    pub cls_sha256: Option<String>,
    pub det_mean: Option<[f32; 3]>,
    pub det_std: Option<[f32; 3]>,
    pub unclip_ratio: Option<f32>,
    pub rec_img_height: Option<u32>,
}

impl CustomModelRegistry {
    /// Load `models.toml` from an explicit path, `./models.toml`, or `<cache_dir>/models.toml`.
    pub fn load(explicit: Option<&Path>, runtime: &RuntimeConfig) -> Result<Self> {
        let path = if let Some(p) = explicit {
            if !p.exists() {
                return Err(OcrError::ModelNotFound(p.to_path_buf()));
            }
            Some(p.to_path_buf())
        } else {
            let local = PathBuf::from("models.toml");
            let cached = resolve_cache_dir(runtime).join("models.toml");
            if local.exists() {
                Some(local)
            } else if cached.exists() {
                Some(cached)
            } else {
                None
            }
        };

        let Some(path) = path else {
            return Ok(Self::default());
        };
        let raw = fs::read_to_string(&path)?;
        toml::from_str(&raw).map_err(|e| {
            OcrError::InvalidConfig(format!("Failed to parse {}: {e}", path.display()))
        })
    }

    /// Apply a custom named model entry onto `OcrConfig` (downloading remote URLs if needed).
    pub fn apply_entry(&self, name: &str, cfg: &mut OcrConfig) -> Result<bool> {
        let Some(entry) = self.models.get(name) else {
            return Ok(false);
        };
        cfg.det.model_path = Some(resolve_source(
            &entry.det,
            entry.det_sha256.as_deref(),
            &cfg.runtime,
        )?);
        cfg.rec.model_path = Some(resolve_source(
            &entry.rec,
            entry.rec_sha256.as_deref(),
            &cfg.runtime,
        )?);
        if let Some(cls) = &entry.cls {
            cfg.cls.model_path = Some(resolve_source(
                cls,
                entry.cls_sha256.as_deref(),
                &cfg.runtime,
            )?);
        }
        if let Some(dict) = &entry.dict {
            cfg.rec.dict_path = Some(resolve_source(dict, None, &cfg.runtime)?);
        }
        if let Some(mean) = entry.det_mean {
            cfg.det.mean = mean;
        }
        if let Some(std) = entry.det_std {
            cfg.det.std = std;
        }
        if let Some(unclip) = entry.unclip_ratio {
            cfg.det.unclip_ratio = unclip;
        }
        if let Some(h) = entry.rec_img_height {
            cfg.rec.img_height = h;
        }
        Ok(true)
    }
}

/// Resolve either a local filesystem path or an `http(s)://` URL into a cached local file.
pub fn resolve_source(
    source: &str,
    expected_sha256: Option<&str>,
    runtime: &RuntimeConfig,
) -> Result<PathBuf> {
    if !source.starts_with("http://") && !source.starts_with("https://") {
        let p = PathBuf::from(source);
        return if p.exists() {
            Ok(p)
        } else {
            Err(OcrError::ModelNotFound(p))
        };
    }

    let filename = source
        .split('?')
        .next()
        .and_then(|s| s.rsplit('/').next())
        .filter(|s| !s.is_empty())
        .unwrap_or("custom_model.onnx");
    let cache_dir = resolve_cache_dir(runtime);
    let dest = cache_dir.join("custom").join(filename);

    if dest.exists() {
        if let Some(exp) = expected_sha256 {
            if sha256_file(&dest)?.eq_ignore_ascii_case(exp) {
                return Ok(dest);
            }
            warn!(
                "Cached custom file {} checksum mismatch, re-downloading",
                dest.display()
            );
        } else {
            return Ok(dest);
        }
    }

    if !runtime.auto_download {
        return Err(OcrError::ModelNotFound(dest));
    }
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)?;
    }

    info!("Downloading custom model from {source}");
    download_to_path(source, &dest)?;
    verify_checksum(&dest, expected_sha256)?;
    Ok(dest)
}

pub fn det_artifact(preset: ModelPreset) -> ModelArtifact {
    match preset {
        ModelPreset::PpOcrV6Tiny => ModelArtifact {
            name: "PP-OCRv6_det_tiny.onnx",
            rel_path: "onnx/PP-OCRv6/det/PP-OCRv6_det_tiny.onnx",
            sha256: Some("f42c0fbd294d95eac1a550e131b277dac97462c8025fa4b6c3cec1b7894bd3d5"),
        },
        ModelPreset::PpOcrV6Small => ModelArtifact {
            name: "PP-OCRv6_det_small.onnx",
            rel_path: "onnx/PP-OCRv6/det/PP-OCRv6_det_small.onnx",
            sha256: Some("090f04abcd9d9a7498bc4ebf677e4cb9bdce1fe4197ddb7e529f1ef44e1ff94f"),
        },
        ModelPreset::PpOcrV6Medium => ModelArtifact {
            name: "PP-OCRv6_det_medium.onnx",
            rel_path: "onnx/PP-OCRv6/det/PP-OCRv6_det_medium.onnx",
            sha256: Some("92078b7355007ccfffcd4c8cd441a3afd4538904d06881b29a155e1e679907c2"),
        },
        ModelPreset::PpOcrV5Mobile => ModelArtifact {
            name: "ch_PP-OCRv5_det_mobile.onnx",
            rel_path: "onnx/PP-OCRv5/det/ch_PP-OCRv5_det_mobile.onnx",
            sha256: Some("4d97c44a20d30a81aad087d6a396b08f786c4635742afc391f6621f5c6ae78ae"),
        },
        ModelPreset::PpOcrV5Server => ModelArtifact {
            name: "ch_PP-OCRv5_det_server.onnx",
            rel_path: "onnx/PP-OCRv5/det/ch_PP-OCRv5_det_server.onnx",
            sha256: Some("0f8846b1d4bba223a2a2f9d9b44022fbc22cc019051a602b41a7fda9667e4cad"),
        },
    }
}

pub fn rec_artifact(preset: ModelPreset) -> ModelArtifact {
    match preset {
        ModelPreset::PpOcrV6Tiny => ModelArtifact {
            name: "PP-OCRv6_rec_tiny.onnx",
            rel_path: "onnx/PP-OCRv6/rec/PP-OCRv6_rec_tiny.onnx",
            sha256: Some("e16e242de5937ad92609223f19bc2aff3727ee40b095f996907c24749bad251b"),
        },
        ModelPreset::PpOcrV6Small => ModelArtifact {
            name: "PP-OCRv6_rec_small.onnx",
            rel_path: "onnx/PP-OCRv6/rec/PP-OCRv6_rec_small.onnx",
            sha256: Some("6f327246b50388f3c176ae304bd95767ea6dc0c9ae92153ef8cbe210b3c14884"),
        },
        ModelPreset::PpOcrV6Medium => ModelArtifact {
            name: "PP-OCRv6_rec_medium.onnx",
            rel_path: "onnx/PP-OCRv6/rec/PP-OCRv6_rec_medium.onnx",
            sha256: Some("eef444829dbbe18d7fea59a3f6eb75647518d2b3a9568d27c92e42940204894b"),
        },
        ModelPreset::PpOcrV5Mobile => ModelArtifact {
            name: "ch_PP-OCRv5_rec_mobile.onnx",
            rel_path: "onnx/PP-OCRv5/rec/ch_PP-OCRv5_rec_mobile.onnx",
            sha256: Some("5825fc7ebf84ae7a412be049820b4d86d77620f204a041697b0494669b1742c5"),
        },
        ModelPreset::PpOcrV5Server => ModelArtifact {
            name: "ch_PP-OCRv5_rec_server.onnx",
            rel_path: "onnx/PP-OCRv5/rec/ch_PP-OCRv5_rec_server.onnx",
            sha256: Some("e09385400eaaaef34ceff54aeb7c4f0f1fe014c27fa8b9905d4709b65746562a"),
        },
    }
}

pub fn cls_artifact(kind: ClsModelKind) -> ModelArtifact {
    match kind {
        ClsModelKind::MobileV2 => ModelArtifact {
            name: "ch_ppocr_mobile_v2.0_cls_mobile.onnx",
            rel_path: "onnx/PP-OCRv4/cls/ch_ppocr_mobile_v2.0_cls_mobile.onnx",
            sha256: Some("e47acedf663230f8863ff1ab0e64dd2d82b838fceb5957146dab185a89d6215c"),
        },
        ClsModelKind::PpLcNet => ModelArtifact {
            name: "ch_PP-LCNet_x0_25_textline_ori_cls_mobile.onnx",
            rel_path: "onnx/PP-OCRv5/cls/ch_PP-LCNet_x0_25_textline_ori_cls_mobile.onnx",
            sha256: Some("54379ae5174d026780215fc748a7f31910dee36818e63d49e17dc598ecc82df7"),
        },
    }
}

pub fn resolve_cache_dir(runtime: &RuntimeConfig) -> PathBuf {
    if let Some(dir) = &runtime.cache_dir {
        return dir.clone();
    }
    for key in ["GLINTOCR_CACHE_DIR", "glintocr_CACHE_DIR"] {
        if let Ok(env_dir) = std::env::var(key)
            && !env_dir.trim().is_empty()
        {
            return PathBuf::from(env_dir);
        }
    }
    if let Some(proj) = ProjectDirs::from("io", "glintocr", "glintocr") {
        return proj.cache_dir().join("models");
    }
    PathBuf::from(".glintocr_cache").join("models")
}

/// Ensure a built-in preset artifact exists locally (downloading & SHA256-verifying if needed).
pub fn ensure_artifact(artifact: &ModelArtifact, runtime: &RuntimeConfig) -> Result<PathBuf> {
    let cache_dir = resolve_cache_dir(runtime);
    let dest = cache_dir.join(artifact.name);

    if dest.exists() {
        if let Some(expected) = artifact.sha256 {
            if sha256_file(&dest)?.eq_ignore_ascii_case(expected) {
                return Ok(dest);
            }
            warn!(
                "Cached model {} checksum mismatch, re-downloading",
                dest.display()
            );
        } else {
            return Ok(dest);
        }
    }

    if !runtime.auto_download {
        return Err(OcrError::ModelNotFound(dest));
    }
    fs::create_dir_all(&cache_dir)?;

    let primary = artifact.primary_url(runtime.use_huggingface_mirror);
    let fallback = artifact.fallback_url(runtime.use_huggingface_mirror);

    info!("Downloading model {} from {}", artifact.name, primary);
    if let Err(err) = download_to_path(&primary, &dest) {
        warn!("Primary download failed ({err}); trying fallback {fallback}");
        download_to_path(&fallback, &dest)?;
    }

    verify_checksum(&dest, artifact.sha256)?;
    info!("Verified model {} ({})", artifact.name, dest.display());
    Ok(dest)
}

fn verify_checksum(path: &Path, expected: Option<&str>) -> Result<()> {
    let Some(expected) = expected else {
        return Ok(());
    };
    let actual = sha256_file(path)?;
    if !actual.eq_ignore_ascii_case(expected) {
        let _ = fs::remove_file(path);
        return Err(OcrError::ChecksumMismatch {
            path: path.to_path_buf(),
            expected: expected.to_string(),
            actual,
        });
    }
    Ok(())
}

pub fn sha256_file(path: &Path) -> Result<String> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

fn download_to_path(url: &str, dest: &Path) -> Result<()> {
    let client = reqwest::blocking::Client::builder()
        .user_agent("glintocr/0.1.0")
        .build()?;
    let mut resp = client.get(url).send()?.error_for_status()?;

    let tmp = dest.with_extension("part");
    let mut out = File::create(&tmp)?;
    io::copy(&mut resp, &mut out)?;
    out.flush()?;
    drop(out);

    if dest.exists() {
        fs::remove_file(dest)?;
    }
    fs::rename(&tmp, dest)?;
    Ok(())
}

/// Download all artifacts for a built-in preset (det + rec + optional cls).
pub fn download_preset(
    preset: ModelPreset,
    include_cls: bool,
    cls_kind: ClsModelKind,
    runtime: &RuntimeConfig,
) -> Result<(PathBuf, PathBuf, Option<PathBuf>)> {
    let det = ensure_artifact(&det_artifact(preset), runtime)?;
    let rec = ensure_artifact(&rec_artifact(preset), runtime)?;
    let cls = if include_cls {
        Some(ensure_artifact(&cls_artifact(cls_kind), runtime)?)
    } else {
        None
    };
    Ok((det, rec, cls))
}
