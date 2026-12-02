use crate::config::{DetConfig, LimitType, Quad, RuntimeConfig, ScoreMode};
use crate::error::{OcrError, Result};
use crate::geometry::{
    extract_contours, min_area_rect, order_mini_box, polygon_mean_score, sort_boxes_reading_order,
    unclip_rect,
};
use crate::image_ops::{dilate_2x2, resize_rgb_fast, write_bgr_chw_normalized};
use crate::session::build_session;
use image::RgbImage;
use ort::session::Session;
use ort::value::Tensor;
use std::path::Path;
use std::time::Instant;

pub struct DetOutput {
    pub boxes: Vec<(Quad, f32)>,
    pub preprocess_ms: f64,
    pub infer_ms: f64,
    pub postprocess_ms: f64,
}

pub struct TextDetector {
    session: Session,
    cfg: DetConfig,
}

impl TextDetector {
    pub fn new(model_path: &Path, cfg: DetConfig, runtime: &RuntimeConfig) -> Result<Self> {
        let session = build_session(model_path, runtime)?;
        Ok(Self { session, cfg })
    }

    pub fn detect(&mut self, img: &RgbImage) -> Result<DetOutput> {
        let src_w = img.width();
        let src_h = img.height();
        if src_w == 0 || src_h == 0 {
            return Err(OcrError::InvalidImageDimensions {
                width: src_w,
                height: src_h,
            });
        }

        // 1. Preprocess
        let t0 = Instant::now();
        let (resize_w, resize_h) = self.compute_resize_dims(src_w, src_h);
        let resized = resize_rgb_fast(img, resize_w, resize_h)?;

        let rw = resize_w as usize;
        let rh = resize_h as usize;
        let mut input_buf = vec![0.0f32; 3 * rh * rw];
        write_bgr_chw_normalized(&resized, self.cfg.mean, self.cfg.std, rw, &mut input_buf);
        let preprocess_ms = t0.elapsed().as_secs_f64() * 1000.0;

        // 2. ONNX Runtime inference
        let t1 = Instant::now();
        let input_tensor = Tensor::from_array(([1usize, 3, rh, rw], input_buf))?;
        let outputs = self.session.run(ort::inputs![input_tensor])?;
        let (out_shape, out_data) = outputs[0].try_extract_tensor::<f32>()?;
        let pred_h = out_shape[out_shape.len() - 2] as usize;
        let pred_w = out_shape[out_shape.len() - 1] as usize;
        let pred_slice = &out_data[..pred_h * pred_w];
        let infer_ms = t1.elapsed().as_secs_f64() * 1000.0;

        // 3. DBNet postprocessing
        let t2 = Instant::now();
        let boxes = postprocess_db(&self.cfg, pred_slice, pred_w, pred_h, src_w, src_h);
        let postprocess_ms = t2.elapsed().as_secs_f64() * 1000.0;

        Ok(DetOutput {
            boxes,
            preprocess_ms,
            infer_ms,
            postprocess_ms,
        })
    }

    fn compute_resize_dims(&self, w: u32, h: u32) -> (u32, u32) {
        let limit = self.cfg.limit_side_len as f32;
        let ratio = match self.cfg.limit_type {
            LimitType::Max => {
                let max_side = w.max(h) as f32;
                if max_side > limit {
                    limit / max_side
                } else {
                    1.0
                }
            }
            LimitType::Min => {
                let min_side = w.min(h) as f32;
                if min_side < limit {
                    limit / min_side
                } else {
                    1.0
                }
            }
        };

        let mut resize_w = ((w as f32 * ratio) as u32).max(32);
        let mut resize_h = ((h as f32 * ratio) as u32).max(32);

        resize_w = (((resize_w as f32 / 32.0).round() as u32) * 32).max(32);
        resize_h = (((resize_h as f32 / 32.0).round() as u32) * 32).max(32);
        (resize_w, resize_h)
    }
}

fn postprocess_db(
    cfg: &DetConfig,
    pred: &[f32],
    pred_w: usize,
    pred_h: usize,
    src_w: u32,
    src_h: u32,
) -> Vec<(Quad, f32)> {
    let mut mask = vec![0u8; pred_w * pred_h];
    let thresh = cfg.thresh;
    for (m, &p) in mask.iter_mut().zip(pred.iter()) {
        *m = if p > thresh { 1 } else { 0 };
    }

    if cfg.use_dilation {
        mask = dilate_2x2(&mask, pred_w, pred_h);
    }

    let contours = extract_contours(&mask, pred_w as u32, pred_h as u32, cfg.max_candidates);

    let scale_x = src_w as f32 / pred_w as f32;
    let scale_y = src_h as f32 / pred_h as f32;
    let max_x = (src_w.saturating_sub(1)) as f32;
    let max_y = (src_h.saturating_sub(1)) as f32;

    let mut results: Vec<(Quad, f32)> = Vec::with_capacity(contours.len());
    for contour in contours {
        let (mini_box, sside) = min_area_rect(&contour);
        if sside < cfg.min_size {
            continue;
        }

        let score = match cfg.score_mode {
            ScoreMode::Fast => polygon_mean_score(pred, pred_w, pred_h, &mini_box),
            ScoreMode::Slow => polygon_mean_score(pred, pred_w, pred_h, &contour),
        };
        if score < cfg.box_thresh {
            continue;
        }

        let (expanded, exp_sside) = unclip_rect(mini_box, cfg.unclip_ratio);
        if exp_sside < cfg.min_size + 2.0 {
            continue;
        }

        let mut scaled = [[0.0f32; 2]; 4];
        for i in 0..4 {
            scaled[i][0] = (expanded[i][0] * scale_x).round().clamp(0.0, max_x);
            scaled[i][1] = (expanded[i][1] * scale_y).round().clamp(0.0, max_y);
        }

        let ordered = order_mini_box(scaled);
        let rect_w = hypot(ordered[0], ordered[1]);
        let rect_h = hypot(ordered[0], ordered[3]);
        if rect_w <= 3.0 || rect_h <= 3.0 {
            continue;
        }
        results.push((ordered, score));
    }

    sort_boxes_reading_order(&mut results);
    results
}

#[inline]
fn hypot(a: [f32; 2], b: [f32; 2]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    (dx * dx + dy * dy).sqrt()
}
