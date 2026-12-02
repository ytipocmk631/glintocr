use crate::config::TextLine;
use serde::{Deserialize, Serialize};

/// Text formatting / layout reconstruction mode applied on top of OCR boxes.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LayoutMode {
    /// One detected text box per line in reading order.
    #[default]
    Raw,
    /// Merge boxes sharing the same horizontal baseline into single lines.
    Line,
    /// Group wrapped lines into paragraphs (`\n\n` between paragraphs).
    Para,
    /// Preserve 2D spatial column alignment on a monospace character grid.
    Layout,
}

impl std::str::FromStr for LayoutMode {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "raw" => Ok(Self::Raw),
            "line" => Ok(Self::Line),
            "para" | "paragraph" => Ok(Self::Para),
            "layout" => Ok(Self::Layout),
            other => Err(format!(
                "Unknown layout mode '{other}'. Valid: raw, line, para, layout"
            )),
        }
    }
}

/// Format OCR lines according to the requested `LayoutMode` without re-running inference.
pub fn format_lines(lines: &[TextLine], mode: LayoutMode) -> String {
    if lines.is_empty() {
        return String::new();
    }
    match mode {
        LayoutMode::Raw => lines
            .iter()
            .map(|l| l.text.as_str())
            .collect::<Vec<_>>()
            .join("\n"),
        LayoutMode::Line => format_line_mode(lines),
        LayoutMode::Para => format_para_mode(lines),
        LayoutMode::Layout => format_layout_mode(lines),
    }
}

struct BoxSpan<'a> {
    text: &'a str,
    x_min: f32,
    y_min: f32,
    x_max: f32,
    y_max: f32,
}

impl<'a> BoxSpan<'a> {
    fn from_line(line: &'a TextLine) -> Self {
        let mut x_min = f32::INFINITY;
        let mut y_min = f32::INFINITY;
        let mut x_max = f32::NEG_INFINITY;
        let mut y_max = f32::NEG_INFINITY;
        for &[x, y] in &line.bbox {
            x_min = x_min.min(x);
            y_min = y_min.min(y);
            x_max = x_max.max(x);
            y_max = y_max.max(y);
        }
        Self {
            text: &line.text,
            x_min,
            y_min,
            x_max,
            y_max,
        }
    }

    fn height(&self) -> f32 {
        (self.y_max - self.y_min).max(1.0)
    }

    fn width(&self) -> f32 {
        (self.x_max - self.x_min).max(1.0)
    }

    fn y_center(&self) -> f32 {
        (self.y_min + self.y_max) * 0.5
    }

    fn char_width(&self) -> f32 {
        let units: f32 = self
            .text
            .chars()
            .map(|c| if is_cjk(c) { 1.0 } else { 0.55 })
            .sum();
        self.width() / units.max(1.0)
    }
}

struct VisualLine<'a> {
    spans: Vec<BoxSpan<'a>>,
    x_min: f32,
    x_max: f32,
    y_min: f32,
    y_max: f32,
}

impl<'a> VisualLine<'a> {
    fn height(&self) -> f32 {
        (self.y_max - self.y_min).max(1.0)
    }

    fn y_center(&self) -> f32 {
        (self.y_min + self.y_max) * 0.5
    }

    fn avg_char_width(&self) -> f32 {
        let sum: f32 = self.spans.iter().map(BoxSpan::char_width).sum();
        sum / self.spans.len().max(1) as f32
    }

    fn join_text(&self) -> String {
        let char_w = self.avg_char_width();
        let mut out = String::new();
        for (i, span) in self.spans.iter().enumerate() {
            if i > 0 {
                let prev = &self.spans[i - 1];
                let gap = span.x_min - prev.x_max;
                if gap > char_w * 2.2 {
                    out.push_str("  ");
                } else if needs_space(prev.text, span.text) || gap > char_w * 0.6 {
                    out.push(' ');
                }
            }
            out.push_str(span.text);
        }
        out
    }
}

fn group_visual_lines(lines: &[TextLine]) -> Vec<VisualLine<'_>> {
    let mut spans: Vec<BoxSpan<'_>> = lines.iter().map(BoxSpan::from_line).collect();
    spans.sort_by(|a, b| {
        a.y_center()
            .total_cmp(&b.y_center())
            .then_with(|| a.x_min.total_cmp(&b.x_min))
    });

    let mut groups: Vec<VisualLine<'_>> = Vec::new();
    for span in spans {
        let matched = groups.iter_mut().find(|g| {
            let overlap = (g.y_max.min(span.y_max) - g.y_min.max(span.y_min)).max(0.0);
            let min_h = g.height().min(span.height());
            overlap / min_h >= 0.45 || (g.y_center() - span.y_center()).abs() <= min_h * 0.45
        });
        if let Some(g) = matched {
            g.x_min = g.x_min.min(span.x_min);
            g.x_max = g.x_max.max(span.x_max);
            g.y_min = g.y_min.min(span.y_min);
            g.y_max = g.y_max.max(span.y_max);
            g.spans.push(span);
        } else {
            groups.push(VisualLine {
                x_min: span.x_min,
                x_max: span.x_max,
                y_min: span.y_min,
                y_max: span.y_max,
                spans: vec![span],
            });
        }
    }

    groups.sort_by(|a, b| a.y_min.total_cmp(&b.y_min));
    for g in &mut groups {
        g.spans.sort_by(|a, b| a.x_min.total_cmp(&b.x_min));
    }
    groups
}

fn format_line_mode(lines: &[TextLine]) -> String {
    group_visual_lines(lines)
        .iter()
        .map(VisualLine::join_text)
        .collect::<Vec<_>>()
        .join("\n")
}

fn format_para_mode(lines: &[TextLine]) -> String {
    let vlines = group_visual_lines(lines);
    if vlines.is_empty() {
        return String::new();
    }

    let mut heights: Vec<f32> = vlines.iter().map(VisualLine::height).collect();
    heights.sort_by(f32::total_cmp);
    let median_h = heights[heights.len() / 2];

    let page_left = vlines.iter().map(|v| v.x_min).fold(f32::INFINITY, f32::min);
    let page_right = vlines
        .iter()
        .map(|v| v.x_max)
        .fold(f32::NEG_INFINITY, f32::max);
    let page_w = (page_right - page_left).max(1.0);

    let mut paragraphs: Vec<String> = Vec::new();
    let mut cur = vlines[0].join_text();

    for i in 1..vlines.len() {
        let prev = &vlines[i - 1];
        let curr = &vlines[i];
        let curr_text = curr.join_text();
        let v_gap = curr.y_min - prev.y_max;
        let char_w = curr.avg_char_width();

        let big_gap = v_gap > median_h * 0.75;
        let indented = curr.x_min - page_left > char_w * 1.5 && (curr.x_min - prev.x_min) > char_w;
        let prev_short_sentence = ends_sentence(&cur) && (prev.x_max - prev.x_min) < page_w * 0.85;
        let new_item = looks_like_heading_or_list(&curr_text);

        if big_gap || indented || prev_short_sentence || new_item {
            paragraphs.push(cur);
            cur = curr_text;
        } else {
            if needs_space(&cur, &curr_text) {
                cur.push(' ');
            }
            cur.push_str(&curr_text);
        }
    }
    paragraphs.push(cur);
    paragraphs.join("\n\n")
}

fn format_layout_mode(lines: &[TextLine]) -> String {
    let vlines = group_visual_lines(lines);
    if vlines.is_empty() {
        return String::new();
    }

    let min_x = vlines.iter().map(|v| v.x_min).fold(f32::INFINITY, f32::min);
    let mut char_widths: Vec<f32> = vlines
        .iter()
        .flat_map(|v| v.spans.iter().map(BoxSpan::char_width))
        .collect();
    char_widths.sort_by(f32::total_cmp);
    // Half-width grid cell so CJK chars take 2 columns and ASCII takes 1 column.
    let col_w = (char_widths[char_widths.len() / 2] * 0.55).max(4.0);

    let mut heights: Vec<f32> = vlines.iter().map(VisualLine::height).collect();
    heights.sort_by(f32::total_cmp);
    let median_h = heights[heights.len() / 2];

    let mut rows: Vec<String> = Vec::with_capacity(vlines.len());
    for (idx, vl) in vlines.iter().enumerate() {
        if idx > 0 {
            let v_gap = vl.y_min - vlines[idx - 1].y_max;
            if v_gap > median_h * 1.1 {
                rows.push(String::new());
            }
        }

        let mut row = String::new();
        let mut cursor_col = 0usize;
        for span in &vl.spans {
            let target_col = ((span.x_min - min_x) / col_w).round().max(0.0) as usize;
            let pad = if target_col > cursor_col {
                target_col - cursor_col
            } else if cursor_col > 0 && needs_space(&row, span.text) {
                1
            } else {
                0
            };
            for _ in 0..pad {
                row.push(' ');
            }
            cursor_col += pad;
            row.push_str(span.text);
            cursor_col += display_width(span.text);
        }
        rows.push(row.trim_end().to_string());
    }
    rows.join("\n")
}

fn display_width(s: &str) -> usize {
    s.chars().map(|c| if is_cjk(c) { 2 } else { 1 }).sum()
}

fn needs_space(left: &str, right: &str) -> bool {
    let (Some(a), Some(b)) = (left.chars().last(), right.chars().next()) else {
        return false;
    };
    if a.is_whitespace() || b.is_whitespace() {
        return false;
    }
    !(is_cjk(a) || is_cjk(b))
}

fn ends_sentence(s: &str) -> bool {
    s.trim_end()
        .chars()
        .last()
        .is_some_and(|c| matches!(c, '。' | '！' | '？' | '.' | '!' | '?' | '：' | ':'))
}

fn looks_like_heading_or_list(s: &str) -> bool {
    let t = s.trim_start();
    t.starts_with("• ")
        || t.starts_with("- ")
        || t.starts_with("一、")
        || t.starts_with("二、")
        || t.starts_with("三、")
        || t.starts_with("四、")
        || t.starts_with("五、")
        || (t.as_bytes().first().is_some_and(u8::is_ascii_digit)
            && matches!(t.as_bytes().get(1), Some(b'.' | b')')))
}

fn is_cjk(c: char) -> bool {
    matches!(
        c as u32,
        0x3000..=0x30FF | 0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xAC00..=0xD7AF | 0xFF00..=0xFFEF
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk(text: &str, x0: f32, y0: f32, x1: f32, y1: f32) -> TextLine {
        TextLine {
            text: text.to_string(),
            confidence: 0.99,
            bbox: [[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
            det_score: 0.99,
            angle: None,
            angle_score: None,
        }
    }

    #[test]
    fn test_line_mode_merges_same_baseline() {
        let lines = vec![
            mk("时间：90分钟", 10.0, 10.0, 120.0, 30.0),
            mk("满分：100分", 200.0, 12.0, 310.0, 32.0),
            mk("第二行内容", 10.0, 50.0, 120.0, 70.0),
        ];
        let out = format_lines(&lines, LayoutMode::Line);
        assert_eq!(out, "时间：90分钟  满分：100分\n第二行内容");
    }

    #[test]
    fn test_para_mode_joins_wrapped_and_splits_paragraphs() {
        let lines = vec![
            mk("这是第一段的第一行文字内容很长", 10.0, 10.0, 300.0, 30.0),
            mk("继续第一段的第二行。", 10.0, 35.0, 180.0, 55.0),
            mk("这是第二段内容。", 10.0, 90.0, 160.0, 110.0),
        ];
        let out = format_lines(&lines, LayoutMode::Para);
        assert_eq!(
            out,
            "这是第一段的第一行文字内容很长继续第一段的第二行。\n\n这是第二段内容。"
        );
    }

    #[test]
    fn test_layout_mode_preserves_columns() {
        let lines = vec![
            mk("Item", 0.0, 0.0, 40.0, 20.0),
            mk("Price", 200.0, 0.0, 250.0, 20.0),
        ];
        let out = format_lines(&lines, LayoutMode::Layout);
        assert!(out.starts_with("Item") && out.ends_with("Price"));
        assert!(out.contains("   "));
    }
}
