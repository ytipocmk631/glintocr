use crate::config::Quad;
use image::GrayImage;
use imageproc::contours::{BorderType, find_contours};

/// Extract binary mask contours using Suzuki-Abe border following (matching `cv2.findContours`).
pub fn extract_contours(mask: &[u8], w: u32, h: u32, max_candidates: usize) -> Vec<Vec<[f32; 2]>> {
    let mut scaled = vec![0u8; mask.len()];
    for (dst, &src) in scaled.iter_mut().zip(mask.iter()) {
        *dst = if src > 0 { 255 } else { 0 };
    }
    let gray = GrayImage::from_raw(w, h, scaled).expect("valid mask dimensions");
    let contours = find_contours::<i32>(&gray);

    contours
        .into_iter()
        .filter(|c| matches!(c.border_type, BorderType::Outer) && c.points.len() >= 3)
        .take(max_candidates)
        .map(|c| {
            c.points
                .into_iter()
                .map(|p| [p.x as f32, p.y as f32])
                .collect()
        })
        .collect()
}

/// Andrew's Monotone Chain convex hull returning vertices in CCW order.
pub fn convex_hull(points: &[[f32; 2]]) -> Vec<[f32; 2]> {
    if points.len() <= 2 {
        return points.to_vec();
    }
    let mut pts = points.to_vec();
    pts.sort_by(|a, b| a[0].total_cmp(&b[0]).then_with(|| a[1].total_cmp(&b[1])));
    pts.dedup_by(|a, b| (a[0] - b[0]).abs() < 1e-6 && (a[1] - b[1]).abs() < 1e-6);
    if pts.len() <= 2 {
        return pts;
    }

    let cross = |o: [f32; 2], a: [f32; 2], b: [f32; 2]| -> f64 {
        (a[0] - o[0]) as f64 * (b[1] - o[1]) as f64 - (a[1] - o[1]) as f64 * (b[0] - o[0]) as f64
    };

    let mut lower = Vec::with_capacity(pts.len());
    for &p in &pts {
        while lower.len() >= 2 && cross(lower[lower.len() - 2], lower[lower.len() - 1], p) <= 0.0 {
            lower.pop();
        }
        lower.push(p);
    }

    let mut upper = Vec::with_capacity(pts.len());
    for &p in pts.iter().rev() {
        while upper.len() >= 2 && cross(upper[upper.len() - 2], upper[upper.len() - 1], p) <= 0.0 {
            upper.pop();
        }
        upper.push(p);
    }

    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

/// Oriented minimum-area bounding rectangle (`cv2.minAreaRect` + `get_mini_boxes`).
/// Returns `(ordered_quad, short_side)`.
pub fn min_area_rect(points: &[[f32; 2]]) -> (Quad, f32) {
    let hull = convex_hull(points);
    if hull.is_empty() {
        return ([[0.0; 2]; 4], 0.0);
    }
    if hull.len() == 1 {
        let p = hull[0];
        return ([p, p, p, p], 0.0);
    }
    if hull.len() == 2 {
        let p0 = hull[0];
        let p1 = hull[1];
        return (order_mini_box([p0, p1, p1, p0]), 0.0);
    }

    let n = hull.len();
    let mut best_area = f64::INFINITY;
    let mut best_rect = [[0.0f32; 2]; 4];
    let mut best_sside = 0.0f32;

    for i in 0..n {
        let p0 = hull[i];
        let p1 = hull[(i + 1) % n];
        let ex = (p1[0] - p0[0]) as f64;
        let ey = (p1[1] - p0[1]) as f64;
        let len = (ex * ex + ey * ey).sqrt();
        if len < 1e-9 {
            continue;
        }
        let ux = ex / len;
        let uy = ey / len;
        let vx = -uy;
        let vy = ux;

        let mut min_u = f64::INFINITY;
        let mut max_u = f64::NEG_INFINITY;
        let mut min_v = f64::INFINITY;
        let mut max_v = f64::NEG_INFINITY;

        for &p in &hull {
            let px = p[0] as f64;
            let py = p[1] as f64;
            let pu = px * ux + py * uy;
            let pv = px * vx + py * vy;
            if pu < min_u {
                min_u = pu;
            }
            if pu > max_u {
                max_u = pu;
            }
            if pv < min_v {
                min_v = pv;
            }
            if pv > max_v {
                max_v = pv;
            }
        }

        let w = max_u - min_u;
        let h = max_v - min_v;
        let area = w * h;
        if area < best_area {
            best_area = area;
            best_sside = w.min(h) as f32;
            let corner = |u: f64, v: f64| -> [f32; 2] {
                [(u * ux + v * vx) as f32, (u * uy + v * vy) as f32]
            };
            best_rect = [
                corner(min_u, min_v),
                corner(max_u, min_v),
                corner(max_u, max_v),
                corner(min_u, max_v),
            ];
        }
    }

    (order_mini_box(best_rect), best_sside)
}

/// Exact analytic unclip for an oriented rectangle matching `DBPostProcess.unclip` + `get_mini_boxes`.
/// Expanding a rectangle `(W, H)` outward by `d = (W*H * unclip_ratio) / (2*(W+H))` yields an
/// enclosing minimum-area rectangle of `(W + 2d, H + 2d)` with identical center and orientation.
pub fn unclip_rect(quad: Quad, unclip_ratio: f32) -> (Quad, f32) {
    let cx = (quad[0][0] + quad[1][0] + quad[2][0] + quad[3][0]) * 0.25;
    let cy = (quad[0][1] + quad[1][1] + quad[2][1] + quad[3][1]) * 0.25;

    let e1x = quad[1][0] - quad[0][0];
    let e1y = quad[1][1] - quad[0][1];
    let e2x = quad[3][0] - quad[0][0];
    let e2y = quad[3][1] - quad[0][1];

    let w = (e1x * e1x + e1y * e1y).sqrt();
    let h = (e2x * e2x + e2y * e2y).sqrt();
    if w < 1e-4 || h < 1e-4 {
        return (quad, w.min(h));
    }

    let area = w * h;
    let perimeter = 2.0 * (w + h);
    let dist = area * unclip_ratio / perimeter;

    let ux = e1x / w;
    let uy = e1y / w;
    let vx = e2x / h;
    let vy = e2y / h;

    let hw = w * 0.5 + dist;
    let hh = h * 0.5 + dist;

    let raw = [
        [cx - ux * hw - vx * hh, cy - uy * hw - vy * hh],
        [cx + ux * hw - vx * hh, cy + uy * hw - vy * hh],
        [cx + ux * hw + vx * hh, cy + uy * hw + vy * hh],
        [cx - ux * hw + vx * hh, cy - uy * hw + vy * hh],
    ];
    let ordered = order_mini_box(raw);
    let sside = (w + 2.0 * dist).min(h + 2.0 * dist);
    (ordered, sside)
}

/// Zero-allocation scanline polygon mean score inside the probability map (`box_score_fast` / `box_score_slow`).
pub fn polygon_mean_score(pred: &[f32], width: usize, height: usize, poly: &[[f32; 2]]) -> f32 {
    if poly.len() < 3 || width == 0 || height == 0 {
        return 0.0;
    }

    let mut min_x = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for &[x, y] in poly {
        if x < min_x {
            min_x = x;
        }
        if x > max_x {
            max_x = x;
        }
        if y < min_y {
            min_y = y;
        }
        if y > max_y {
            max_y = y;
        }
    }

    let xmin = (min_x.floor() as isize).clamp(0, width as isize - 1) as usize;
    let xmax = (max_x.ceil() as isize).clamp(0, width as isize - 1) as usize;
    let ymin = (min_y.floor() as isize).clamp(0, height as isize - 1) as usize;
    let ymax = (max_y.ceil() as isize).clamp(0, height as isize - 1) as usize;

    let n = poly.len();
    let mut intersections = Vec::with_capacity(16);
    let mut sum = 0.0f64;
    let mut count = 0usize;

    for y in ymin..=ymax {
        let yf = y as f32 + 0.5;
        intersections.clear();
        for i in 0..n {
            let [x1, y1] = poly[i];
            let [x2, y2] = poly[(i + 1) % n];
            if (y1 <= yf && y2 > yf) || (y2 <= yf && y1 > yf) {
                let x_int = x1 + (yf - y1) * (x2 - x1) / (y2 - y1);
                intersections.push(x_int);
            }
        }
        intersections.sort_by(|a, b| a.total_cmp(b));

        let row_off = y * width;
        let mut idx = 0;
        while idx + 1 < intersections.len() {
            let x_start =
                (intersections[idx].ceil() as isize).clamp(xmin as isize, xmax as isize) as usize;
            let x_end = (intersections[idx + 1].floor() as isize)
                .clamp(xmin as isize, xmax as isize) as usize;
            if x_start <= x_end {
                for x in x_start..=x_end {
                    sum += pred[row_off + x] as f64;
                    count += 1;
                }
            }
            idx += 2;
        }
    }

    if count == 0 {
        // Fallback for 1px-thin polygons: sample bbox center.
        let cx = ((xmin + xmax) / 2).min(width - 1);
        let cy = ((ymin + ymax) / 2).min(height - 1);
        return pred[cy * width + cx];
    }
    (sum / count as f64) as f32
}

/// Order 4 points as `[tl, tr, br, bl]` matching `DBPostProcess.get_mini_boxes` & `order_points_clockwise`.
pub fn order_mini_box(mut pts: Quad) -> Quad {
    pts.sort_by(|a, b| a[0].total_cmp(&b[0]));

    let (tl, bl) = if pts[1][1] > pts[0][1] {
        (pts[0], pts[1])
    } else {
        (pts[1], pts[0])
    };
    let (tr, br) = if pts[3][1] > pts[2][1] {
        (pts[2], pts[3])
    } else {
        (pts[3], pts[2])
    };

    [tl, tr, br, bl]
}

/// Sort detected boxes in natural top-to-bottom, left-to-right reading order
/// (exact match to RapidOCR `TextDetector.sorted_boxes` with `y_threshold = 10.0`).
pub fn sort_boxes_reading_order(boxes: &mut [(Quad, f32)]) {
    if boxes.len() <= 1 {
        return;
    }

    // Step 1: stable sort by top-left Y
    boxes.sort_by(|a, b| a.0[0][1].total_cmp(&b.0[0][1]));

    // Step 2: group adjacent boxes whose Y difference < 10px into the same line, then sort each line by X
    let mut start = 0;
    while start < boxes.len() {
        let mut end = start + 1;
        while end < boxes.len() && (boxes[end].0[0][1] - boxes[end - 1].0[0][1]) < 10.0 {
            end += 1;
        }
        boxes[start..end].sort_by(|a, b| a.0[0][0].total_cmp(&b.0[0][0]));
        start = end;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_min_area_rect_axis_aligned() {
        let pts = [[10.0, 20.0], [110.0, 20.0], [110.0, 40.0], [10.0, 40.0]];
        let (quad, sside) = min_area_rect(&pts);
        assert!((sside - 20.0).abs() < 1e-3);
        assert!((quad[0][0] - 10.0).abs() < 1e-3);
        assert!((quad[0][1] - 20.0).abs() < 1e-3);
        assert!((quad[2][0] - 110.0).abs() < 1e-3);
        assert!((quad[2][1] - 40.0).abs() < 1e-3);
    }

    #[test]
    fn test_unclip_rect_matches_formula() {
        // 100 x 20 box: area=2000, perimeter=240, unclip_ratio=1.5 => dist = 12.5
        let quad = [[10.0, 20.0], [110.0, 20.0], [110.0, 40.0], [10.0, 40.0]];
        let (exp, sside) = unclip_rect(quad, 1.5);
        assert!((sside - 45.0).abs() < 1e-3);
        assert!((exp[0][0] - (-2.5)).abs() < 1e-3);
        assert!((exp[0][1] - 7.5).abs() < 1e-3);
        assert!((exp[2][0] - 122.5).abs() < 1e-3);
        assert!((exp[2][1] - 52.5).abs() < 1e-3);
    }
}
