use crate::config::{Quad, TextLine};
use crate::error::{OcrError, Result};
use fast_image_resize::images::{Image, ImageRef};
use fast_image_resize::{FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer};
use image::imageops;
use image::{Rgb, RgbImage};

/// SIMD-accelerated bilinear resize of an RGB image.
pub fn resize_rgb_fast(src: &RgbImage, dst_w: u32, dst_h: u32) -> Result<RgbImage> {
    if dst_w == 0 || dst_h == 0 {
        return Err(OcrError::InvalidImageDimensions {
            width: dst_w,
            height: dst_h,
        });
    }
    if src.width() == dst_w && src.height() == dst_h {
        return Ok(src.clone());
    }

    let src_view = ImageRef::new(src.width(), src.height(), src.as_raw(), PixelType::U8x3)
        .map_err(|e| OcrError::InvalidConfig(format!("resize input error: {e}")))?;
    let mut dst_img = Image::new(dst_w, dst_h, PixelType::U8x3);

    let options = ResizeOptions::new().resize_alg(ResizeAlg::Convolution(FilterType::Bilinear));
    Resizer::new()
        .resize(&src_view, &mut dst_img, &options)
        .map_err(|e| OcrError::InvalidConfig(format!("resize error: {e}")))?;

    RgbImage::from_raw(dst_w, dst_h, dst_img.into_vec()).ok_or(OcrError::InvalidImageDimensions {
        width: dst_w,
        height: dst_h,
    })
}

/// Fused single-pass RGB->BGR reorder + normalize + HWC->CHW into `dst` (shape `[3, h, pad_w]`).
/// Right columns `src.width()..pad_w` stay zero-padded.
#[inline]
pub fn write_bgr_chw_normalized(
    src: &RgbImage,
    mean: [f32; 3],
    std: [f32; 3],
    pad_w: usize,
    dst: &mut [f32],
) {
    let w = src.width() as usize;
    let h = src.height() as usize;
    let plane = h * pad_w;
    debug_assert!(dst.len() >= 3 * plane && w <= pad_w);

    let [s0, s1, s2] = std.map(|s| 1.0 / (255.0 * s));
    let [b0, b1, b2] = [0, 1, 2].map(|i| -mean[i] / std[i]);

    let raw = src.as_raw();
    let (ch0, rest) = dst.split_at_mut(plane);
    let (ch1, rest) = rest.split_at_mut(plane);
    let ch2 = &mut rest[..plane];

    for y in 0..h {
        let src_row = &raw[y * w * 3..(y + 1) * w * 3];
        let off = y * pad_w;
        for x in 0..w {
            let p = &src_row[x * 3..x * 3 + 3];
            // PaddleOCR/RapidOCR models expect OpenCV BGR order: ch0=B, ch1=G, ch2=R.
            ch0[off + x] = p[2] as f32 * s0 + b0;
            ch1[off + x] = p[1] as f32 * s1 + b1;
            ch2[off + x] = p[0] as f32 * s2 + b2;
        }
    }
}

/// 2x2 morphological dilation matching `cv2.dilate(mask, np.ones((2, 2)))`.
pub fn dilate_2x2(mask: &[u8], w: usize, h: usize) -> Vec<u8> {
    let mut out = vec![0u8; w * h];
    for y in 0..h {
        let row = y * w;
        let prev = y.saturating_sub(1) * w;
        for x in 0..w {
            let x0 = x.saturating_sub(1);
            out[row + x] = mask[row + x] | mask[row + x0] | mask[prev + x] | mask[prev + x0];
        }
    }
    out
}

/// Perspective crop of a 4-point clockwise quad matching PaddleOCR `get_rotate_crop_image`.
/// Automatically rotates vertical text crops (`h / w >= 1.5`) 90 degrees counterclockwise.
pub fn warp_perspective_crop(src: &RgbImage, quad: Quad) -> RgbImage {
    let crop_w = dist(quad[0], quad[1])
        .max(dist(quad[2], quad[3]))
        .round()
        .max(1.0) as u32;
    let crop_h = dist(quad[0], quad[3])
        .max(dist(quad[1], quad[2]))
        .round()
        .max(1.0) as u32;

    let dst_pts = [
        [0.0, 0.0],
        [crop_w as f64, 0.0],
        [crop_w as f64, crop_h as f64],
        [0.0, crop_h as f64],
    ];
    let src_pts = quad.map(|[x, y]| [x as f64, y as f64]);
    let h_inv = compute_homography(dst_pts, src_pts);

    let sw = src.width() as i32;
    let sh = src.height() as i32;
    let sw_u = src.width() as usize;
    let src_raw = src.as_raw();

    let mut out_buf = vec![0u8; (crop_w * crop_h * 3) as usize];
    for dy in 0..crop_h {
        let yf = dy as f64;
        let row_base = (dy * crop_w * 3) as usize;
        for dx in 0..crop_w {
            let xf = dx as f64;
            let denom = h_inv[6] * xf + h_inv[7] * yf + h_inv[8];
            let sx = (h_inv[0] * xf + h_inv[1] * yf + h_inv[2]) / denom;
            let sy = (h_inv[3] * xf + h_inv[4] * yf + h_inv[5]) / denom;

            let x0 = sx.floor() as i32;
            let y0 = sy.floor() as i32;
            let fx = (sx - x0 as f64) as f32;
            let fy = (sy - y0 as f64) as f32;

            let cx0 = x0.clamp(0, sw - 1) as usize;
            let cx1 = (x0 + 1).clamp(0, sw - 1) as usize;
            let cy0 = y0.clamp(0, sh - 1) as usize;
            let cy1 = (y0 + 1).clamp(0, sh - 1) as usize;

            let w00 = (1.0 - fx) * (1.0 - fy);
            let w10 = fx * (1.0 - fy);
            let w01 = (1.0 - fx) * fy;
            let w11 = fx * fy;

            let i00 = (cy0 * sw_u + cx0) * 3;
            let i10 = (cy0 * sw_u + cx1) * 3;
            let i01 = (cy1 * sw_u + cx0) * 3;
            let i11 = (cy1 * sw_u + cx1) * 3;

            let out_idx = row_base + (dx as usize) * 3;
            for c in 0..3 {
                let val = src_raw[i00 + c] as f32 * w00
                    + src_raw[i10 + c] as f32 * w10
                    + src_raw[i01 + c] as f32 * w01
                    + src_raw[i11 + c] as f32 * w11;
                out_buf[out_idx + c] = val.round().clamp(0.0, 255.0) as u8;
            }
        }
    }

    let cropped = RgbImage::from_raw(crop_w, crop_h, out_buf).expect("valid crop dimensions");
    if (crop_h as f32) / (crop_w as f32) >= 1.5 {
        imageops::rotate270(&cropped)
    } else {
        cropped
    }
}

/// Draw detected OCR quad boxes onto a copy of the image (for `--vis` debugging).
pub fn draw_ocr_boxes(src: &RgbImage, lines: &[TextLine]) -> RgbImage {
    let mut out = src.clone();
    let color = Rgb([0u8, 220, 80]);
    for line in lines {
        for i in 0..4 {
            let [x0, y0] = line.bbox[i];
            let [x1, y1] = line.bbox[(i + 1) % 4];
            draw_thick_line(&mut out, x0, y0, x1, y1, color);
        }
    }
    out
}

fn draw_thick_line(img: &mut RgbImage, x0: f32, y0: f32, x1: f32, y1: f32, color: Rgb<u8>) {
    let dx = x1 - x0;
    let dy = y1 - y0;
    let steps = dx.abs().max(dy.abs()).ceil().max(1.0) as i32;
    let (w, h) = (img.width() as i32, img.height() as i32);
    for i in 0..=steps {
        let t = i as f32 / steps as f32;
        let cx = (x0 + dx * t).round() as i32;
        let cy = (y0 + dy * t).round() as i32;
        for oy in -1..=1 {
            for ox in -1..=1 {
                let (px, py) = (cx + ox, cy + oy);
                if px >= 0 && px < w && py >= 0 && py < h {
                    img.put_pixel(px as u32, py as u32, color);
                }
            }
        }
    }
}

#[inline]
fn dist(a: [f32; 2], b: [f32; 2]) -> f32 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

/// Solve 3x3 homography mapping `src[i] -> dst[i]` for 4 point pairs via Gaussian elimination.
fn compute_homography(src: [[f64; 2]; 4], dst: [[f64; 2]; 4]) -> [f64; 9] {
    let mut a = [[0.0f64; 9]; 8];
    for i in 0..4 {
        let [x, y] = src[i];
        let [u, v] = dst[i];
        a[2 * i] = [x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y, u];
        a[2 * i + 1] = [0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y, v];
    }

    for col in 0..8 {
        let pivot = a
            .iter()
            .enumerate()
            .skip(col)
            .max_by(|(_, r1), (_, r2)| r1[col].abs().total_cmp(&r2[col].abs()))
            .map(|(idx, _)| idx)
            .unwrap_or(col);
        a.swap(col, pivot);

        let diag = a[col][col];
        if diag.abs() < 1e-12 {
            return [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        }
        for val in &mut a[col][col..] {
            *val /= diag;
        }
        let pivot_row = a[col];
        for (row_idx, row) in a.iter_mut().enumerate() {
            if row_idx == col {
                continue;
            }
            let factor = row[col];
            if factor.abs() > 1e-15 {
                for (cell, &p) in row[col..].iter_mut().zip(&pivot_row[col..]) {
                    *cell -= factor * p;
                }
            }
        }
    }

    [
        a[0][8], a[1][8], a[2][8], a[3][8], a[4][8], a[5][8], a[6][8], a[7][8], 1.0,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rotate270_matches_numpy_rot90() {
        let mut img = RgbImage::new(3, 2);
        for (x, v) in [1u8, 2, 3].into_iter().enumerate() {
            img.put_pixel(x as u32, 0, Rgb([v, 0, 0]));
        }
        for (x, v) in [4u8, 5, 6].into_iter().enumerate() {
            img.put_pixel(x as u32, 1, Rgb([v, 0, 0]));
        }
        let r = imageops::rotate270(&img);
        assert_eq!(r.dimensions(), (2, 3));
        assert_eq!(r.get_pixel(0, 0)[0], 3);
        assert_eq!(r.get_pixel(1, 0)[0], 6);
        assert_eq!(r.get_pixel(0, 2)[0], 1);
        assert_eq!(r.get_pixel(1, 2)[0], 4);
    }

    #[test]
    fn test_homography_identity_crop() {
        let mut img = RgbImage::new(20, 10);
        for y in 0..10 {
            for x in 0..20 {
                img.put_pixel(x, y, Rgb([x as u8 * 10, y as u8 * 20, 128]));
            }
        }
        let quad = [[2.0, 2.0], [12.0, 2.0], [12.0, 8.0], [2.0, 8.0]];
        let crop = warp_perspective_crop(&img, quad);
        assert_eq!(crop.dimensions(), (10, 6));
        assert_eq!(crop.get_pixel(0, 0)[0], 20);
        assert_eq!(crop.get_pixel(0, 0)[1], 40);
    }
}
