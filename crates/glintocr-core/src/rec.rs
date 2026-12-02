use crate::config::{ExecutionProvider, RecConfig, RuntimeConfig};
use crate::error::{OcrError, Result};
use crate::image_ops::{resize_rgb_fast, write_bgr_chw_normalized};
use crate::session::{build_session, detect_input_hw, read_embedded_characters};
use image::RgbImage;
use ort::session::Session;
use ort::value::Tensor;
use rayon::prelude::*;
use std::fs;
use std::path::Path;
use std::time::Instant;
use tracing::info;

const GPU_DEFAULT_BATCH_SIZE: usize = 16;

pub struct RecOutput {
    pub texts: Vec<(String, f32)>,
    pub preprocess_ms: f64,
    pub infer_ms: f64,
    pub decode_ms: f64,
}

pub struct TextRecognizer {
    session: Session,
    cfg: RecConfig,
    /// Fixed-shape batching + width bucketing avoids cuDNN's 1-slot shape-cache thrashing on GPU.
    gpu_mode: bool,
    /// CTC vocabulary: index 0 = "blank", 1..=N = model chars, N+1 = " ".
    vocab: Vec<String>,
}

impl TextRecognizer {
    pub fn new(model_path: &Path, mut cfg: RecConfig, runtime: &RuntimeConfig) -> Result<Self> {
        let session = build_session(model_path, runtime)?;
        if let (Some(h), _) = detect_input_hw(&session)
            && h != cfg.img_height
        {
            info!(
                "Auto-detected rec input height {h} (overriding default {})",
                cfg.img_height
            );
            cfg.img_height = h;
        }
        let gpu_mode = matches!(
            runtime.provider,
            ExecutionProvider::Cuda
                | ExecutionProvider::TensorRt
                | ExecutionProvider::DirectMl
                | ExecutionProvider::Auto
        );
        if gpu_mode && cfg.batch_size == RecConfig::default().batch_size {
            cfg.batch_size = GPU_DEFAULT_BATCH_SIZE;
        }
        let raw_chars = if let Some(dict_path) = &cfg.dict_path {
            load_dictionary_file(dict_path)?
        } else if let Some(embedded) = read_embedded_characters(&session) {
            embedded
        } else {
            return Err(OcrError::MissingDictionary);
        };

        let mut vocab = Vec::with_capacity(raw_chars.len() + 2);
        vocab.push(String::from("blank"));
        vocab.extend(raw_chars);
        vocab.push(String::from(" "));

        Ok(Self {
            session,
            cfg,
            gpu_mode,
            vocab,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    pub fn recognize(&mut self, crops: &[RgbImage]) -> Result<RecOutput> {
        let n = crops.len();
        if n == 0 {
            return Ok(RecOutput {
                texts: Vec::new(),
                preprocess_ms: 0.0,
                infer_ms: 0.0,
                decode_ms: 0.0,
            });
        }

        // Sort by aspect ratio so every batch packs tightly with minimal zero-padding.
        let mut indices: Vec<usize> = (0..n).collect();
        indices.sort_by(|&a, &b| aspect_ratio(&crops[a]).total_cmp(&aspect_ratio(&crops[b])));

        let mut results = vec![(String::new(), 0.0f32); n];
        let batch_size = self.cfg.batch_size.max(1);
        let img_h = self.cfg.img_height;
        let base_wh_ratio = self.cfg.img_width as f32 / img_h as f32;
        let h_usize = img_h as usize;

        let (mut preprocess_ms, mut infer_ms, mut decode_ms) = (0.0, 0.0, 0.0);

        for batch_indices in indices.chunks(batch_size) {
            let bs = batch_indices.len();

            // 1. Parallel SIMD resize + fused BGR normalization
            let t0 = Instant::now();
            let max_wh_ratio = batch_indices
                .iter()
                .map(|&i| aspect_ratio(&crops[i]))
                .fold(base_wh_ratio, f32::max);
            let raw_w = ((img_h as f32 * max_wh_ratio) as u32).max(1);
            let target_w = if self.gpu_mode {
                let bucket = self.cfg.img_width.max(320);
                raw_w.div_ceil(bucket) * bucket
            } else {
                raw_w
            };
            let infer_bs = if self.gpu_mode { batch_size } else { bs };
            let w_usize = target_w as usize;
            let single_elems = 3 * h_usize * w_usize;

            let mut batch_buf = vec![0.0f32; infer_bs * single_elems];
            batch_buf[..bs * single_elems]
                .par_chunks_mut(single_elems)
                .zip(batch_indices.par_iter())
                .try_for_each(|(dst, &idx)| preprocess_crop(&crops[idx], img_h, target_w, dst))?;
            preprocess_ms += t0.elapsed().as_secs_f64() * 1000.0;

            // 2. ONNX Runtime batched inference
            let t1 = Instant::now();
            let input = Tensor::from_array(([infer_bs, 3, h_usize, w_usize], batch_buf))?;
            let outputs = self.session.run(ort::inputs![input])?;
            let (out_shape, out_data) = outputs[0].try_extract_tensor::<f32>()?;
            infer_ms += t1.elapsed().as_secs_f64() * 1000.0;

            // 3. Parallel vectorized CTC greedy decode
            let t2 = Instant::now();
            if out_shape.len() != 3 {
                return Err(OcrError::InferenceOutput(format!(
                    "Expected 3D rec output [B, T, C], got shape {out_shape:?}"
                )));
            }
            let seq_len = out_shape[1] as usize;
            let num_classes = out_shape[2] as usize;
            let stride = seq_len * num_classes;

            let decoded: Vec<(usize, (String, f32))> = batch_indices
                .par_iter()
                .enumerate()
                .map(|(bi, &orig_idx)| {
                    let logits = &out_data[bi * stride..(bi + 1) * stride];
                    (
                        orig_idx,
                        ctc_decode_sample(&self.vocab, logits, seq_len, num_classes),
                    )
                })
                .collect();
            for (orig_idx, res) in decoded {
                results[orig_idx] = res;
            }
            decode_ms += t2.elapsed().as_secs_f64() * 1000.0;
        }

        Ok(RecOutput {
            texts: results,
            preprocess_ms,
            infer_ms,
            decode_ms,
        })
    }
}

#[inline]
fn aspect_ratio(img: &RgbImage) -> f32 {
    img.width() as f32 / img.height().max(1) as f32
}

fn preprocess_crop(crop: &RgbImage, img_h: u32, target_w: u32, dst: &mut [f32]) -> Result<()> {
    let resized_w = ((img_h as f32 * aspect_ratio(crop)).ceil() as u32).clamp(1, target_w);
    let resized = resize_rgb_fast(crop, resized_w, img_h)?;
    write_bgr_chw_normalized(&resized, [0.5; 3], [0.5; 3], target_w as usize, dst);
    Ok(())
}

#[inline]
fn ctc_decode_sample(
    vocab: &[String],
    logits: &[f32],
    seq_len: usize,
    num_classes: usize,
) -> (String, f32) {
    let mut text = String::with_capacity(seq_len);
    let mut prob_sum = 0.0f64;
    let mut prob_count = 0usize;
    let mut prev_idx: Option<usize> = None;

    for t in 0..seq_len {
        let row = &logits[t * num_classes..(t + 1) * num_classes];
        let (best_idx, best_val) = fast_argmax_f32(row);

        let is_dup = prev_idx == Some(best_idx);
        prev_idx = Some(best_idx);

        if best_idx == 0 || is_dup {
            continue;
        }
        if let Some(ch) = vocab.get(best_idx) {
            text.push_str(ch);
            prob_sum += best_val as f64;
            prob_count += 1;
        }
    }

    let conf = if prob_count > 0 {
        (prob_sum / prob_count as f64) as f32
    } else {
        0.0
    };
    (text, conf)
}

/// 8-lane chunked argmax that auto-vectorizes cleanly to AVX2/NEON max instructions.
#[inline]
fn fast_argmax_f32(slice: &[f32]) -> (usize, f32) {
    let mut best_val = f32::NEG_INFINITY;
    let mut best_idx = 0usize;

    let (chunks, remainder) = slice.as_chunks::<8>();
    for (ci, chunk) in chunks.iter().enumerate() {
        let m0 = chunk[0].max(chunk[1]).max(chunk[2].max(chunk[3]));
        let m1 = chunk[4].max(chunk[5]).max(chunk[6].max(chunk[7]));
        if m0.max(m1) > best_val {
            let base = ci * 8;
            for (k, &v) in chunk.iter().enumerate() {
                if v > best_val {
                    best_val = v;
                    best_idx = base + k;
                }
            }
        }
    }

    let rem_base = chunks.len() * 8;
    for (k, &v) in remainder.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = rem_base + k;
        }
    }
    (best_idx, best_val)
}

fn load_dictionary_file(path: &Path) -> Result<Vec<String>> {
    Ok(fs::read_to_string(path)?
        .lines()
        .map(|l| l.trim_end_matches('\r').to_string())
        .collect())
}
