use crate::config::{ClsConfig, ClsModelKind, RuntimeConfig};
use crate::error::Result;
use crate::image_ops::{resize_rgb_fast, write_bgr_chw_normalized};
use crate::session::{ManagedSession, build_managed_session, detect_input_hw};
use image::{RgbImage, imageops};
use ort::value::Tensor;
use std::path::Path;
use std::time::Instant;
use tracing::info;

pub struct ClsResult {
    pub angle: i32,
    pub score: f32,
}

pub struct TextClassifier {
    session: ManagedSession,
    cfg: ClsConfig,
    img_h: u32,
    img_w: u32,
    crop_long_lines: bool,
}

impl TextClassifier {
    pub fn new(model_path: &Path, cfg: ClsConfig, runtime: &RuntimeConfig) -> Result<Self> {
        let session = build_managed_session(model_path, runtime)?;
        let (default_h, default_w) = match cfg.kind {
            ClsModelKind::MobileV2 => (48, 192),
            ClsModelKind::PpLcNet => (80, 160),
        };
        let (det_h, det_w) = detect_input_hw(session.session());
        let img_h = det_h.unwrap_or(default_h);
        let img_w = det_w.unwrap_or(default_w);
        // Classic 48x192 mobile_v2.0 cls needs center-cropping on long lines; 80x160 PP-LCNet expects full lines.
        let crop_long_lines = img_h == 48 && img_w == 192;
        if det_h.is_some() || det_w.is_some() {
            info!(
                "Auto-detected cls input shape [3, {img_h}, {img_w}] (crop_long_lines={crop_long_lines})"
            );
        }
        Ok(Self {
            session,
            cfg,
            img_h,
            img_w,
            crop_long_lines,
        })
    }

    pub fn active_provider(&self) -> &'static str {
        self.session.active_provider()
    }

    /// Classify orientation (`0` or `180`) for each crop and rotate 180-degree lines in place.
    pub fn classify_and_rotate(&mut self, crops: &mut [RgbImage]) -> Result<(Vec<ClsResult>, f64)> {
        let t0 = Instant::now();
        let n = crops.len();
        if n == 0 {
            return Ok((Vec::new(), 0.0));
        }

        let mut results: Vec<ClsResult> = (0..n)
            .map(|_| ClsResult {
                angle: 0,
                score: 1.0,
            })
            .collect();

        let batch_size = self.cfg.batch_size.max(1);
        let h = self.img_h as usize;
        let w = self.img_w as usize;
        let single_elems = 3 * h * w;
        let mean = [0.5f32; 3];
        let std = [0.5f32; 3];

        for chunk_start in (0..n).step_by(batch_size) {
            let chunk_end = (chunk_start + batch_size).min(n);
            let bs = chunk_end - chunk_start;
            let mut batch_buf = vec![0.0f32; bs * single_elems];

            for (bi, idx) in (chunk_start..chunk_end).enumerate() {
                let img = &crops[idx];
                let mut src_w = img.width();
                let src_h = img.height();

                // Classic mobile_v2.0 cls crops the center of long lines to avoid squeezing.
                let cropped_view;
                let work_img: &RgbImage = if self.crop_long_lines {
                    let keep_w =
                        ((src_h as f32) * (self.img_w as f32) / (self.img_h as f32)).ceil() as u32;
                    if src_w > keep_w {
                        let left = (src_w - keep_w) / 2;
                        cropped_view =
                            image::imageops::crop_imm(img, left, 0, keep_w, src_h).to_image();
                        src_w = keep_w;
                        &cropped_view
                    } else {
                        img
                    }
                } else {
                    img
                };

                let ratio = src_w as f32 / (src_h.max(1) as f32);
                let resized_w = ((self.img_h as f32 * ratio).ceil() as u32).clamp(1, self.img_w);
                let resized = resize_rgb_fast(work_img, resized_w, self.img_h)?;
                write_bgr_chw_normalized(
                    &resized,
                    mean,
                    std,
                    w,
                    &mut batch_buf[bi * single_elems..(bi + 1) * single_elems],
                );
            }

            let input_tensor = Tensor::from_array(([bs, 3, h, w], batch_buf))?;
            let outputs = self.session.run(ort::inputs![input_tensor])?;
            let (out_shape, out_data) = outputs[0].try_extract_tensor::<f32>()?;
            let num_classes = out_shape[out_shape.len() - 1] as usize;

            for (bi, idx) in (chunk_start..chunk_end).enumerate() {
                let row = &out_data[bi * num_classes..(bi + 1) * num_classes];
                let (best_cls, &best_score) = row
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap_or((0, &0.0));
                let angle = if best_cls == 1 { 180 } else { 0 };
                if angle == 180 && best_score > self.cfg.thresh {
                    crops[idx] = imageops::rotate180(&crops[idx]);
                }
                results[idx] = ClsResult {
                    angle,
                    score: best_score,
                };
            }
        }

        Ok((results, t0.elapsed().as_secs_f64() * 1000.0))
    }
}
