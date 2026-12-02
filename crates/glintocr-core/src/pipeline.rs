use crate::cls::TextClassifier;
use crate::config::{OcrConfig, OcrResult, OcrTimings, TextLine};
use crate::det::TextDetector;
use crate::error::Result;
use crate::image_ops::{resize_rgb_fast, warp_perspective_crop};
use crate::model_hub::{cls_artifact, det_artifact, ensure_artifact, rec_artifact};
use crate::rec::TextRecognizer;
use image::RgbImage;
use rayon::prelude::*;
use std::path::Path;
use std::time::Instant;

/// End-to-end GlintOCR engine holding loaded ONNX sessions for detection, optional
/// orientation classification, and recognition.
pub struct GlintOCR {
    detector: TextDetector,
    classifier: Option<TextClassifier>,
    recognizer: TextRecognizer,
    config: OcrConfig,
}

impl GlintOCR {
    /// Create a new engine from configuration (auto-downloading preset models if needed).
    pub fn new(config: OcrConfig) -> Result<Self> {
        let det_path = match &config.det.model_path {
            Some(p) => p.clone(),
            None => ensure_artifact(&det_artifact(config.preset), &config.runtime)?,
        };
        let rec_path = match &config.rec.model_path {
            Some(p) => p.clone(),
            None => ensure_artifact(&rec_artifact(config.preset), &config.runtime)?,
        };
        let cls_path = if config.cls.enabled {
            Some(match &config.cls.model_path {
                Some(p) => p.clone(),
                None => ensure_artifact(&cls_artifact(config.cls.kind), &config.runtime)?,
            })
        } else {
            None
        };

        let detector = TextDetector::new(&det_path, config.det.clone(), &config.runtime)?;
        let classifier = match cls_path {
            Some(p) => Some(TextClassifier::new(
                &p,
                config.cls.clone(),
                &config.runtime,
            )?),
            None => None,
        };
        let recognizer = TextRecognizer::new(&rec_path, config.rec.clone(), &config.runtime)?;

        Ok(Self {
            detector,
            classifier,
            recognizer,
            config,
        })
    }

    pub fn config(&self) -> &OcrConfig {
        &self.config
    }

    pub fn vocab_size(&self) -> usize {
        self.recognizer.vocab_size()
    }

    /// Run OCR directly on an image file path (detects format from file magic bytes, not extension).
    pub fn ocr_path(&mut self, path: impl AsRef<Path>) -> Result<OcrResult> {
        let img = image::ImageReader::open(path)?
            .with_guessed_format()?
            .decode()?
            .into_rgb8();
        self.ocr_rgb(&img)
    }

    /// Run OCR on encoded image bytes (JPEG, PNG, WebP, BMP, TIFF, GIF).
    pub fn ocr_bytes(&mut self, bytes: &[u8]) -> Result<OcrResult> {
        let img = image::load_from_memory(bytes)?.into_rgb8();
        self.ocr_rgb(&img)
    }

    /// Run OCR on an in-memory `RgbImage`.
    pub fn ocr_rgb(&mut self, img: &RgbImage) -> Result<OcrResult> {
        let t_total = Instant::now();
        let orig_w = img.width();
        let orig_h = img.height();

        // Optional global downscale for ultra-high-res images (mirrors RapidOCR Global.max_side_len).
        let (work_img, scale_back_x, scale_back_y) = self.preprocess_global_scale(img)?;
        let active_img = work_img.as_ref().unwrap_or(img);

        // 1. Text detection
        let det_out = self.detector.detect(active_img)?;
        if det_out.boxes.is_empty() {
            return Ok(OcrResult {
                lines: Vec::new(),
                image_width: orig_w,
                image_height: orig_h,
                timings: OcrTimings {
                    det_preprocess_ms: det_out.preprocess_ms,
                    det_infer_ms: det_out.infer_ms,
                    det_postprocess_ms: det_out.postprocess_ms,
                    total_ms: t_total.elapsed().as_secs_f64() * 1000.0,
                    ..Default::default()
                },
            });
        }

        // 2. Parallel perspective cropping of all detected text regions
        let t_crop = Instant::now();
        let mut crops: Vec<RgbImage> = if det_out.boxes.len() >= 4 {
            det_out
                .boxes
                .par_iter()
                .map(|(quad, _)| warp_perspective_crop(active_img, *quad))
                .collect()
        } else {
            det_out
                .boxes
                .iter()
                .map(|(quad, _)| warp_perspective_crop(active_img, *quad))
                .collect()
        };
        let crop_ms = t_crop.elapsed().as_secs_f64() * 1000.0;

        // 3. Optional textline orientation classification
        let (cls_results, cls_ms) = if let Some(cls) = &mut self.classifier {
            let (res, ms) = cls.classify_and_rotate(&mut crops)?;
            (Some(res), ms)
        } else {
            (None, 0.0)
        };

        // 4. Batched text recognition
        let rec_out = self.recognizer.recognize(&crops)?;

        // 5. Assemble filtered structured results (rescaling coords back to original image space)
        let mut lines = Vec::with_capacity(det_out.boxes.len());
        let score_thresh = self.config.rec.score_thresh;

        for (i, ((quad, det_score), (text, conf))) in
            det_out.boxes.into_iter().zip(rec_out.texts).enumerate()
        {
            if text.is_empty() || conf < score_thresh {
                continue;
            }
            let mapped_quad =
                if (scale_back_x - 1.0).abs() > 1e-6 || (scale_back_y - 1.0).abs() > 1e-6 {
                    [
                        [quad[0][0] * scale_back_x, quad[0][1] * scale_back_y],
                        [quad[1][0] * scale_back_x, quad[1][1] * scale_back_y],
                        [quad[2][0] * scale_back_x, quad[2][1] * scale_back_y],
                        [quad[3][0] * scale_back_x, quad[3][1] * scale_back_y],
                    ]
                } else {
                    quad
                };

            let (angle, angle_score) = cls_results
                .as_ref()
                .and_then(|v| v.get(i))
                .map(|c| (Some(c.angle), Some(c.score)))
                .unwrap_or((None, None));

            lines.push(TextLine {
                text,
                confidence: conf,
                bbox: mapped_quad,
                det_score,
                angle,
                angle_score,
            });
        }

        Ok(OcrResult {
            lines,
            image_width: orig_w,
            image_height: orig_h,
            timings: OcrTimings {
                det_preprocess_ms: det_out.preprocess_ms,
                det_infer_ms: det_out.infer_ms,
                det_postprocess_ms: det_out.postprocess_ms,
                crop_ms,
                cls_ms,
                rec_preprocess_ms: rec_out.preprocess_ms,
                rec_infer_ms: rec_out.infer_ms,
                rec_decode_ms: rec_out.decode_ms,
                total_ms: t_total.elapsed().as_secs_f64() * 1000.0,
            },
        })
    }

    fn preprocess_global_scale(&self, img: &RgbImage) -> Result<(Option<RgbImage>, f32, f32)> {
        let w = img.width();
        let h = img.height();
        let max_side = w.max(h);
        if self.config.max_side_len > 0 && max_side > self.config.max_side_len {
            let ratio = self.config.max_side_len as f32 / max_side as f32;
            let nw = ((w as f32 * ratio).round() as u32).max(1);
            let nh = ((h as f32 * ratio).round() as u32).max(1);
            let resized = resize_rgb_fast(img, nw, nh)?;
            return Ok((Some(resized), w as f32 / nw as f32, h as f32 / nh as f32));
        }
        Ok((None, 1.0, 1.0))
    }
}
