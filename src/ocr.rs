// Copyright 2026 The Nimer Project Contributors
// SPDX-License-Identifier: Apache-2.0

//! Clean-room Hebrew + English architectural scan OCR and label/scale post-processing.
//!
//! Two-tier pipeline (zero copyleft dependencies, zero non-commercial weights):
//! 1. Tier 1: Optional external `tesseract` CLI (`-l heb+eng --psm 11 tsv`, falling back
//!    to `-l eng` when Hebrew trained data is unavailable).
//! 2. Tier 2: Built-in zero-dependency pure-Rust glyph-template recognizer calibrated on
//!    clean-room ISO-3098 architectural Hebrew (`א..ת`, `״`, `׳`) and ASCII/metric symbols
//!    (`0..9`, `:`, `.`, `+`, `-`, `±`, `/`, `"`, `m`, `c`, `H`, `=`).

use crate::preprocess::{BinaryMask, GrayBuffer};
use crate::types::{BBox2, Point2};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::process::Command;
use std::sync::OnceLock;

const NORM_W: usize = 16;
const NORM_H: usize = 24;

/// A single recognized text line in raster pixel coordinates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecognizedTextLine {
    pub text: String,
    pub bbox_px: BBox2,
    pub center_px: Point2,
    pub confidence: f64,
    pub engine: String,
    pub requires_user_confirmation: bool,
}

/// Optional scale hint parsed from recognized scan annotations (`1:50`, `1:100`, etc.).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScanScaleHint {
    pub denominator: u32,
    pub label: String,
    pub confidence: f64,
    pub requires_user_confirmation: bool,
}

/// Recognize Hebrew and English architectural labels on a preprocessed scan.
pub fn recognize_text_lines(gray: &GrayBuffer, binary: &BinaryMask) -> Vec<RecognizedTextLine> {
    if let Some(lines) = try_tesseract_ocr(gray)
        && !lines.is_empty()
    {
        return lines;
    }
    recognize_template_ocr(binary)
}

fn tesseract_lang() -> Option<&'static str> {
    static LANG: OnceLock<Option<&'static str>> = OnceLock::new();
    *LANG.get_or_init(|| {
        let out = Command::new("tesseract")
            .arg("--list-langs")
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        let txt = String::from_utf8_lossy(&out.stdout);
        let has_heb = txt.lines().any(|l| l.trim() == "heb");
        let has_eng = txt.lines().any(|l| l.trim() == "eng");
        if has_heb && has_eng {
            Some("heb+eng")
        } else if has_heb {
            Some("heb")
        } else if has_eng {
            Some("eng")
        } else {
            None
        }
    })
}

fn try_tesseract_ocr(gray: &GrayBuffer) -> Option<Vec<RecognizedTextLine>> {
    let lang = tesseract_lang()?;
    let png = gray.to_png_bytes().ok()?;
    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp = std::env::temp_dir().join(format!("nimer-scan-ocr-{}-{ts}.png", std::process::id()));
    std::fs::write(&tmp, png).ok()?;
    let out = Command::new("tesseract")
        .arg(&tmp)
        .arg("stdout")
        .arg("-l")
        .arg(lang)
        .arg("--psm")
        .arg("11")
        .arg("tsv")
        .output();
    let _ = std::fs::remove_file(&tmp);
    let out = out.ok()?;
    if !out.status.success() {
        return None;
    }
    let tsv = String::from_utf8_lossy(&out.stdout);
    type TsvWord = (i32, i32, i32, i32, f64, String);
    let mut lines_by_key: std::collections::BTreeMap<(i32, i32, i32), Vec<TsvWord>> =
        std::collections::BTreeMap::new();
    for row in tsv.lines().skip(1) {
        let cols: Vec<&str> = row.split('\t').collect();
        if cols.len() < 12 || cols[0] != "5" {
            continue;
        }
        let text = cols[11].trim();
        if text.is_empty() {
            continue;
        }
        let conf = cols[10].parse::<f64>().unwrap_or(-1.0);
        if conf < 35.0 {
            continue;
        }
        let block = cols[2].parse::<i32>().unwrap_or(0);
        let par = cols[3].parse::<i32>().unwrap_or(0);
        let line = cols[4].parse::<i32>().unwrap_or(0);
        let left = cols[6].parse::<i32>().unwrap_or(0);
        let top = cols[7].parse::<i32>().unwrap_or(0);
        let w = cols[8].parse::<i32>().unwrap_or(0);
        let h = cols[9].parse::<i32>().unwrap_or(0);
        lines_by_key.entry((block, par, line)).or_default().push((
            left,
            top,
            left + w,
            top + h,
            conf / 100.0,
            text.to_string(),
        ));
    }
    let mut results = Vec::new();
    for words in lines_by_key.into_values() {
        let min_x = words.iter().map(|w| w.0).min().unwrap_or(0) as f64;
        let min_y = words.iter().map(|w| w.1).min().unwrap_or(0) as f64;
        let max_x = words.iter().map(|w| w.2).max().unwrap_or(0) as f64;
        let max_y = words.iter().map(|w| w.3).max().unwrap_or(0) as f64;
        let avg_conf = words.iter().map(|w| w.4).sum::<f64>() / words.len().max(1) as f64;
        let joined = words
            .iter()
            .map(|w| w.5.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        let cleaned = postprocess_ocr_text(&joined);
        if !cleaned.is_empty() {
            results.push(RecognizedTextLine {
                text: cleaned,
                bbox_px: BBox2 {
                    min: Point2::new(min_x, min_y),
                    max: Point2::new(max_x, max_y),
                },
                center_px: Point2::new((min_x + max_x) * 0.5, (min_y + max_y) * 0.5),
                confidence: avg_conf.clamp(0.0, 0.99),
                engine: format!("tesseract:{lang}"),
                requires_user_confirmation: true,
            });
        }
    }
    Some(results)
}

#[derive(Clone)]
struct CompBox {
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
    area: usize,
}

impl CompBox {
    fn width(&self) -> usize {
        self.x1 - self.x0 + 1
    }
    fn height(&self) -> usize {
        self.y1 - self.y0 + 1
    }
    fn cy(&self) -> f64 {
        (self.y0 + self.y1) as f64 * 0.5
    }
}

fn recognize_template_ocr(binary: &BinaryMask) -> Vec<RecognizedTextLine> {
    let w = binary.width as usize;
    let h = binary.height as usize;
    if w < 16 || h < 16 {
        return Vec::new();
    }

    let mut visited = vec![false; w * h];
    let mut comps: Vec<CompBox> = Vec::new();
    let mut queue = VecDeque::new();

    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            if binary.data[idx] == 0 || visited[idx] {
                continue;
            }
            visited[idx] = true;
            queue.clear();
            queue.push_back((x, y));
            let (mut x0, mut y0, mut x1, mut y1, mut area) = (x, y, x, y, 0usize);
            while let Some((cx, cy)) = queue.pop_front() {
                area += 1;
                x0 = x0.min(cx);
                y0 = y0.min(cy);
                x1 = x1.max(cx);
                y1 = y1.max(cy);
                if area > 4000 {
                    // Too large to be a single glyph (wall, frame, border).
                    continue;
                }
                for dy in -1isize..=1 {
                    for dx in -1isize..=1 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let nx = cx as isize + dx;
                        let ny = cy as isize + dy;
                        if nx >= 0 && ny >= 0 && (nx as usize) < w && (ny as usize) < h {
                            let ni = (ny as usize) * w + (nx as usize);
                            if binary.data[ni] != 0 && !visited[ni] {
                                visited[ni] = true;
                                queue.push_back((nx as usize, ny as usize));
                            }
                        }
                    }
                }
            }
            let bw = x1 - x0 + 1;
            let bh = y1 - y0 + 1;
            let bbox_area = (bw * bh).max(1);
            let fill = area as f64 / bbox_area as f64;
            let is_large_solid = bw >= 12 && bh >= 12 && fill > 0.92;
            if (2..=56).contains(&bw)
                && (2..=72).contains(&bh)
                && area >= 4
                && fill >= 0.06
                && !is_large_solid
            {
                comps.push(CompBox {
                    x0,
                    y0,
                    x1,
                    y1,
                    area,
                });
            }
        }
    }

    // Keep glyph-height components (and small quote/colon dots adjacent to taller glyphs).
    let tall_heights: Vec<usize> = comps
        .iter()
        .filter(|c| c.height() >= 8 && c.height() <= 64 && c.width() >= 3)
        .map(CompBox::height)
        .collect();
    if tall_heights.is_empty() {
        return Vec::new();
    }

    // Merge tiny split strokes that belong to multi-part glyphs (e.g. `״`, `"`, `:`, `=`, `±`)
    // when they sit right beside or directly above/below one another within tight horizontal overlap.
    comps.sort_by_key(|c| (c.x0, c.y0));
    let mut merged: Vec<CompBox> = Vec::new();
    let mut used = vec![false; comps.len()];
    for i in 0..comps.len() {
        if used[i] {
            continue;
        }
        let mut cur = comps[i].clone();
        used[i] = true;
        if cur.height() <= 16 && cur.width() <= 16 {
            for (j, other) in comps.iter().enumerate().skip(i + 1) {
                if used[j] || other.height() > 16 || other.width() > 16 {
                    continue;
                }
                let x_gap = other.x0.saturating_sub(cur.x1);
                let ov_x = (cur.x1.min(other.x1) as isize) - (cur.x0.max(other.x0) as isize);
                let y_gap = if other.y0 > cur.y1 {
                    other.y0 - cur.y1
                } else {
                    cur.y0.saturating_sub(other.y1)
                };
                // Vertical stack (`:` / `=` / `±`) or tight double-quote pair (`"` / `״`)
                let vertical_stack = ov_x >= -1
                    && y_gap <= 14
                    && (cur.y1.max(other.y1) - cur.y0.min(other.y0)) <= 28;
                let quote_pair = cur.height() <= 12
                    && other.height() <= 12
                    && x_gap <= 6
                    && cur.cy().sub_abs(other.cy()) <= 3.0;
                if vertical_stack || quote_pair {
                    cur.x0 = cur.x0.min(other.x0);
                    cur.y0 = cur.y0.min(other.y0);
                    cur.x1 = cur.x1.max(other.x1);
                    cur.y1 = cur.y1.max(other.y1);
                    cur.area += other.area;
                    used[j] = true;
                }
            }
        }
        merged.push(cur);
    }

    // Group horizontally collinear components into text lines.
    merged.sort_by_key(|c| (c.y0, c.x0));
    let mut lines: Vec<Vec<CompBox>> = Vec::new();
    for c in merged {
        if let Some(line) = lines.iter_mut().find(|ln| {
            let ref_h = ln
                .iter()
                .map(CompBox::height)
                .max()
                .unwrap_or(10)
                .max(c.height()) as f64;
            let avg_cy = ln.iter().map(CompBox::cy).sum::<f64>() / ln.len() as f64;
            let min_x = ln.iter().map(|g| g.x0).min().unwrap_or(0);
            let max_x = ln.iter().map(|g| g.x1).max().unwrap_or(0);
            let x_dist = if c.x0 > max_x {
                c.x0 - max_x
            } else {
                min_x.saturating_sub(c.x1)
            };
            (c.cy() - avg_cy).abs() <= ref_h * 0.65 && (x_dist as f64) <= ref_h * 2.4
        }) {
            line.push(c);
        } else {
            lines.push(vec![c]);
        }
    }

    let templates = build_reference_templates();
    let mut out = Vec::new();
    for mut line in lines {
        if line.len() < 2 {
            continue;
        }
        let max_h = line.iter().map(CompBox::height).max().unwrap_or(0);
        if max_h < 8 {
            continue;
        }
        line.sort_by_key(|c| c.x0);
        let line_min_y = line.iter().map(|c| c.y0).min().unwrap_or(0);
        let line_max_y = line.iter().map(|c| c.y1).max().unwrap_or(0);
        let line_span = (line_max_y.saturating_sub(line_min_y) + 1).max(1) as f64;
        let mut visual_chars = String::new();
        let mut conf_sum = 0.0f64;
        let mut matched_cnt = 0usize;
        let mut prev_x1: Option<usize> = None;
        let mut min_x = usize::MAX;
        let mut min_y = usize::MAX;
        let mut max_x = 0usize;
        let mut max_y = 0usize;

        for box_c in &line {
            if let Some(px1) = prev_x1
                && box_c.x0 > px1
                && (box_c.x0 - px1) as f64 > (max_h as f64) * 0.55
            {
                visual_chars.push(' ');
            }
            prev_x1 = Some(box_c.x1);
            min_x = min_x.min(box_c.x0);
            min_y = min_y.min(box_c.y0);
            max_x = max_x.max(box_c.x1);
            max_y = max_y.max(box_c.y1);

            let norm = normalize_crop(binary, box_c);
            let aspect = box_c.width() as f64 / box_c.height().max(1) as f64;
            let rel_h = box_c.height() as f64 / line_span;
            let rel_cy = (box_c.cy() - line_min_y as f64) / line_span;
            let mut best = ('?', 0.0f64);
            for tpl in &templates {
                let dice = dice_similarity(&norm, &tpl.bitmap);
                let ar_diff = (aspect - tpl.aspect).abs();
                let mut score = dice - (ar_diff * 0.16).min(0.32);
                // Distinguish short upper marks (`"`, `'`) and low dots (`.`) from full-height glyphs
                match tpl.ch {
                    '"' | '״' | '\'' | '׳' => {
                        if rel_h > 0.55 || rel_cy > 0.52 {
                            score -= 0.35;
                        }
                    }
                    '.' => {
                        if rel_h > 0.45 || rel_cy < 0.58 {
                            score -= 0.35;
                        }
                    }
                    ':' => {
                        if rel_cy < 0.28 || rel_cy > 0.74 || aspect > 0.75 {
                            score -= 0.25;
                        }
                    }
                    _ => {
                        if rel_h < 0.45 {
                            score -= 0.25;
                        }
                    }
                }
                if score > best.1 {
                    best = (tpl.ch, score);
                }
            }
            if best.1 >= 0.45 {
                visual_chars.push(best.0);
                conf_sum += best.1;
                matched_cnt += 1;
            }
        }
        if matched_cnt < 2 {
            continue;
        }
        let avg_conf = conf_sum / matched_cnt as f64;
        if avg_conf < 0.55 {
            continue;
        }
        let logical = visual_to_logical_scan_text(&visual_chars);
        let cleaned = postprocess_ocr_text(&logical);
        if cleaned.chars().count() < 2 {
            continue;
        }
        out.push(RecognizedTextLine {
            text: cleaned,
            bbox_px: BBox2 {
                min: Point2::new(min_x as f64, min_y as f64),
                max: Point2::new(max_x as f64, max_y as f64),
            },
            center_px: Point2::new((min_x + max_x) as f64 * 0.5, (min_y + max_y) as f64 * 0.5),
            confidence: (avg_conf * 0.92).clamp(0.30, 0.92),
            engine: "nimer-template-heb+eng".to_string(),
            requires_user_confirmation: true,
        });
    }
    out
}

trait SubAbs {
    fn sub_abs(self, other: f64) -> f64;
}
impl SubAbs for f64 {
    fn sub_abs(self, other: f64) -> f64 {
        (self - other).abs()
    }
}

/// Normalize OCR output: strip BiDi formatting chars, normalize `''` -> `"`, and fix common
/// Israeli architectural OCR confusions.
pub fn postprocess_ocr_text(raw: &str) -> String {
    let stripped: String = raw
        .chars()
        .filter(|&c| {
            !matches!(
                c,
                '\u{200E}'
                    | '\u{200F}'
                    | '\u{202A}'..='\u{202E}'
                    | '\u{2066}'..='\u{2069}'
                    | '\u{FEFF}'
            )
        })
        .collect();
    let trimmed = stripped.trim().replace("''", "\"").replace('״', "\"");
    trimmed.replace("ממייד", "ממ\"ד").replace("קנ\"ם", "קנ\"מ")
}

/// Classify a recognized Hebrew/English scan room label into a canonical room `use_kind`.
pub fn classify_scan_room_label(raw: &str) -> Option<&'static str> {
    let s = postprocess_ocr_text(raw);
    let low = s.to_lowercase();
    if s.contains("מבואת ממ") || s.contains("מבואה ממ") {
        return Some("corridor");
    }
    if s.contains("ממ\"ד")
        || s.contains("ממד")
        || s.contains("ממ\"ק")
        || s.contains("ממק")
        || s.contains("מקלט")
        || s.contains("מרחב מוגן")
        || low.contains("mamad")
        || low.contains("shelter")
    {
        return Some("shelter");
    }
    if s.contains("חדר רטוב")
        || s.contains("רחצה")
        || s.contains("אמבטיה")
        || s.contains("מקלחת")
        || low.contains("bath")
    {
        return Some("bathroom");
    }
    if s.contains("שירותים") || low.contains("toilet") || low.contains("wc") {
        return Some("toilet");
    }
    if s.contains("מטבח") || low.contains("kitchen") {
        return Some("kitchen");
    }
    if s.contains("מרפסת") || low.contains("balcony") {
        return Some("balcony");
    }
    if s.contains("מסדרון") || s.contains("מבואה") || low.contains("corridor") {
        return Some("corridor");
    }
    if s.contains("מחסן") || low.contains("storage") {
        return Some("storage");
    }
    if s.contains("סלון")
        || s.contains("מגורים")
        || s.contains("שינה")
        || low.contains("living")
        || low.contains("bed")
    {
        return Some("habitable");
    }
    None
}

/// Parse an architectural scale ratio (`1:50`, `1 : 100`, `קנ"מ 1:50`) from recognized scan lines.
pub fn extract_scale_hint(lines: &[RecognizedTextLine]) -> Option<ScanScaleHint> {
    const STD_SCALES: &[u32] = &[10, 20, 25, 50, 75, 100, 125, 200, 250, 500, 1000];
    for ln in lines {
        let chars: Vec<char> = ln.text.chars().collect();
        let mut i = 0;
        while i + 2 < chars.len() {
            if chars[i] == '1' {
                let mut k = i + 1;
                while k < chars.len() && chars[k].is_whitespace() {
                    k += 1;
                }
                if k < chars.len() && chars[k] == ':' {
                    let mut j = k + 1;
                    while j < chars.len() && chars[j].is_whitespace() {
                        j += 1;
                    }
                    let d_start = j;
                    while j < chars.len() && chars[j].is_ascii_digit() {
                        j += 1;
                    }
                    if j > d_start
                        && let Ok(denom) =
                            chars[d_start..j].iter().collect::<String>().parse::<u32>()
                        && STD_SCALES.contains(&denom)
                    {
                        return Some(ScanScaleHint {
                            denominator: denom,
                            label: format!("1:{denom}"),
                            confidence: ln.confidence,
                            requires_user_confirmation: true,
                        });
                    }
                }
            }
            i += 1;
        }
    }
    None
}

fn visual_to_logical_scan_text(visual: &str) -> String {
    if !visual
        .chars()
        .any(|c| ('\u{05D0}'..='\u{05EA}').contains(&c))
    {
        return visual.to_string();
    }
    // Reverse RTL Hebrew runs left-to-right -> right-to-left while keeping LTR numbers intact.
    let chars: Vec<char> = visual.chars().collect();
    let mut tokens: Vec<String> = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let ch = chars[i];
        if ch.is_ascii_alphanumeric() {
            let start = i;
            i += 1;
            while i < chars.len()
                && (chars[i].is_ascii_alphanumeric() || matches!(chars[i], ':' | '.' | '/' | '-'))
            {
                i += 1;
            }
            tokens.push(chars[start..i].iter().collect());
        } else {
            tokens.push(ch.to_string());
            i += 1;
        }
    }
    tokens.into_iter().rev().collect()
}

struct GlyphTemplate {
    ch: char,
    aspect: f64,
    bitmap: [u8; NORM_W * NORM_H],
}

fn glyph_strokes(ch: char) -> &'static [(f32, f32, f32, f32)] {
    // Clean-room normalized [0..1]x[0..1] architectural stroke glyphs (y=0 top, y=1 bottom).
    match ch {
        'א' => &[
            (0.15, 0.1, 0.85, 0.9),
            (0.85, 0.1, 0.5, 0.5),
            (0.5, 0.5, 0.15, 0.9),
        ],
        'ב' => &[
            (0.15, 0.15, 0.8, 0.15),
            (0.8, 0.15, 0.8, 0.88),
            (0.1, 0.88, 0.92, 0.88),
        ],
        'ג' => &[
            (0.2, 0.15, 0.72, 0.15),
            (0.72, 0.15, 0.72, 0.9),
            (0.72, 0.65, 0.2, 0.9),
        ],
        'ד' => &[(0.1, 0.15, 0.92, 0.15), (0.75, 0.15, 0.75, 0.9)],
        'ה' => &[
            (0.15, 0.15, 0.85, 0.15),
            (0.85, 0.15, 0.85, 0.9),
            (0.18, 0.45, 0.18, 0.9),
        ],
        'ו' => &[(0.35, 0.15, 0.65, 0.15), (0.65, 0.15, 0.65, 0.9)],
        'ז' => &[(0.15, 0.15, 0.85, 0.15), (0.5, 0.15, 0.5, 0.9)],
        'ח' => &[
            (0.15, 0.15, 0.85, 0.15),
            (0.15, 0.15, 0.15, 0.9),
            (0.85, 0.15, 0.85, 0.9),
        ],
        'ט' => &[
            (0.15, 0.15, 0.15, 0.88),
            (0.15, 0.88, 0.85, 0.88),
            (0.85, 0.88, 0.85, 0.15),
            (0.55, 0.15, 0.85, 0.15),
        ],
        'י' => &[(0.35, 0.15, 0.68, 0.15), (0.68, 0.15, 0.68, 0.52)],
        'כ' | 'ך' => &[
            (0.15, 0.15, 0.85, 0.15),
            (0.85, 0.15, 0.85, 0.88),
            (0.15, 0.88, 0.85, 0.88),
        ],
        'ל' => &[
            (0.2, 0.05, 0.2, 0.3),
            (0.2, 0.3, 0.82, 0.3),
            (0.82, 0.3, 0.82, 0.6),
            (0.82, 0.6, 0.25, 0.92),
        ],
        'מ' => &[
            (0.15, 0.20, 0.15, 0.90),
            (0.15, 0.20, 0.85, 0.20),
            (0.85, 0.20, 0.85, 0.88),
            (0.50, 0.88, 0.85, 0.88),
            (0.15, 0.35, 0.38, 0.10),
        ],
        'ם' => &[
            (0.15, 0.15, 0.85, 0.15),
            (0.85, 0.15, 0.85, 0.88),
            (0.15, 0.88, 0.85, 0.88),
            (0.15, 0.15, 0.15, 0.88),
        ],
        'נ' => &[
            (0.35, 0.15, 0.72, 0.15),
            (0.72, 0.15, 0.72, 0.88),
            (0.2, 0.88, 0.72, 0.88),
        ],
        'ן' => &[(0.35, 0.15, 0.68, 0.15), (0.68, 0.15, 0.68, 0.96)],
        'ס' => &[
            (0.15, 0.15, 0.85, 0.15),
            (0.85, 0.15, 0.85, 0.75),
            (0.5, 0.9, 0.85, 0.75),
            (0.15, 0.75, 0.5, 0.9),
            (0.15, 0.15, 0.15, 0.75),
        ],
        'ע' => &[
            (0.18, 0.15, 0.25, 0.85),
            (0.25, 0.85, 0.85, 0.85),
            (0.85, 0.15, 0.85, 0.85),
        ],
        'פ' | 'ף' => &[
            (0.15, 0.15, 0.85, 0.15),
            (0.85, 0.15, 0.85, 0.88),
            (0.15, 0.88, 0.85, 0.88),
            (0.15, 0.15, 0.15, 0.55),
            (0.15, 0.55, 0.45, 0.55),
        ],
        'צ' | 'ץ' => &[
            (0.18, 0.15, 0.62, 0.65),
            (0.82, 0.15, 0.62, 0.65),
            (0.15, 0.88, 0.85, 0.88),
            (0.85, 0.88, 0.85, 0.65),
        ],
        'ק' => &[
            (0.15, 0.15, 0.85, 0.15),
            (0.85, 0.15, 0.85, 0.7),
            (0.18, 0.4, 0.18, 0.96),
        ],
        'ר' => &[(0.15, 0.15, 0.82, 0.15), (0.82, 0.15, 0.82, 0.9)],
        'ש' => &[
            (0.12, 0.15, 0.12, 0.88),
            (0.5, 0.15, 0.5, 0.88),
            (0.88, 0.15, 0.88, 0.88),
            (0.12, 0.88, 0.88, 0.88),
        ],
        'ת' => &[
            (0.2, 0.15, 0.88, 0.15),
            (0.88, 0.15, 0.88, 0.9),
            (0.2, 0.15, 0.2, 0.88),
            (0.05, 0.88, 0.2, 0.88),
        ],
        '"' | '״' => &[(0.3, 0.12, 0.3, 0.36), (0.7, 0.12, 0.7, 0.36)],
        '\'' | '׳' => &[(0.5, 0.12, 0.5, 0.36)],
        '0' => &[
            (0.32, 0.10, 0.68, 0.10),
            (0.68, 0.10, 0.82, 0.28),
            (0.82, 0.28, 0.82, 0.72),
            (0.82, 0.72, 0.68, 0.90),
            (0.68, 0.90, 0.32, 0.90),
            (0.32, 0.90, 0.18, 0.72),
            (0.18, 0.72, 0.18, 0.28),
            (0.18, 0.28, 0.32, 0.10),
        ],
        '1' => &[
            (0.3, 0.25, 0.55, 0.1),
            (0.55, 0.1, 0.55, 0.9),
            (0.28, 0.9, 0.82, 0.9),
        ],
        '2' => &[
            (0.2, 0.1, 0.8, 0.1),
            (0.8, 0.1, 0.8, 0.5),
            (0.8, 0.5, 0.2, 0.5),
            (0.2, 0.5, 0.2, 0.9),
            (0.2, 0.9, 0.8, 0.9),
        ],
        '3' => &[
            (0.2, 0.1, 0.8, 0.1),
            (0.8, 0.1, 0.8, 0.9),
            (0.25, 0.5, 0.8, 0.5),
            (0.2, 0.9, 0.8, 0.9),
        ],
        '4' => &[
            (0.2, 0.1, 0.2, 0.5),
            (0.2, 0.5, 0.8, 0.5),
            (0.72, 0.1, 0.72, 0.9),
        ],
        '5' => &[
            (0.8, 0.1, 0.2, 0.1),
            (0.2, 0.1, 0.2, 0.5),
            (0.2, 0.5, 0.8, 0.5),
            (0.8, 0.5, 0.8, 0.9),
            (0.2, 0.9, 0.8, 0.9),
        ],
        '6' => &[
            (0.8, 0.1, 0.2, 0.1),
            (0.2, 0.1, 0.2, 0.9),
            (0.2, 0.5, 0.8, 0.5),
            (0.8, 0.5, 0.8, 0.9),
            (0.2, 0.9, 0.8, 0.9),
        ],
        '7' => &[(0.2, 0.1, 0.8, 0.1), (0.8, 0.1, 0.35, 0.9)],
        '8' => &[
            (0.2, 0.1, 0.8, 0.1),
            (0.8, 0.1, 0.8, 0.9),
            (0.2, 0.9, 0.8, 0.9),
            (0.2, 0.1, 0.2, 0.9),
            (0.2, 0.5, 0.8, 0.5),
        ],
        '9' => &[
            (0.2, 0.1, 0.8, 0.1),
            (0.2, 0.1, 0.2, 0.5),
            (0.2, 0.5, 0.8, 0.5),
            (0.8, 0.1, 0.8, 0.9),
            (0.2, 0.9, 0.8, 0.9),
        ],
        ':' => &[(0.5, 0.28, 0.5, 0.36), (0.5, 0.68, 0.5, 0.76)],
        '.' => &[(0.5, 0.82, 0.5, 0.92)],
        '+' => &[(0.15, 0.5, 0.85, 0.5), (0.5, 0.15, 0.5, 0.85)],
        '-' => &[(0.15, 0.5, 0.85, 0.5)],
        '±' => &[
            (0.15, 0.38, 0.85, 0.38),
            (0.5, 0.1, 0.5, 0.66),
            (0.15, 0.85, 0.85, 0.85),
        ],
        '=' => &[(0.15, 0.35, 0.85, 0.35), (0.15, 0.65, 0.85, 0.65)],
        '/' => &[(0.15, 0.9, 0.85, 0.1)],
        _ => &[],
    }
}

fn rasterize_template(ch: char) -> GlyphTemplate {
    const SRC_W: usize = 24;
    const SRC_H: usize = 32;
    let mut src = [0u8; SRC_W * SRC_H];
    let strokes = glyph_strokes(ch);
    for &(x0, y0, x1, y1) in strokes {
        // Match the relative stroke thickness used by `draw_text_on_gray` (`0.08 * gh`).
        draw_seg_on_bmp(&mut src, (SRC_W, SRC_H), (x0, y0), (x1, y1), 2.45);
    }
    let mut x0 = SRC_W;
    let mut y0 = SRC_H;
    let mut x1 = 0usize;
    let mut y1 = 0usize;
    let mut any = false;
    for y in 0..SRC_H {
        for x in 0..SRC_W {
            if src[y * SRC_W + x] != 0 {
                x0 = x0.min(x);
                y0 = y0.min(y);
                x1 = x1.max(x);
                y1 = y1.max(y);
                any = true;
            }
        }
    }
    let mut bmp = [0u8; NORM_W * NORM_H];
    let aspect = if any {
        let bw = (x1 - x0 + 1) as f64;
        let bh = (y1 - y0 + 1) as f64;
        for ty in 0..NORM_H {
            for tx in 0..NORM_W {
                let sx = x0 as f64 + ((tx as f64 + 0.5) / NORM_W as f64) * bw;
                let sy = y0 as f64 + ((ty as f64 + 0.5) / NORM_H as f64) * bh;
                let ix = (sx.floor() as usize).clamp(x0, x1);
                let iy = (sy.floor() as usize).clamp(y0, y1);
                if src[iy * SRC_W + ix] != 0 {
                    bmp[ty * NORM_W + tx] = 1;
                }
            }
        }
        (bw * (0.72 / (SRC_W as f64 / SRC_H as f64))) / bh.max(1.0)
    } else {
        0.72
    };
    GlyphTemplate {
        ch,
        aspect,
        bitmap: bmp,
    }
}

fn build_reference_templates() -> Vec<GlyphTemplate> {
    const CHARS: &[char] = &[
        'א', 'ב', 'ג', 'ד', 'ה', 'ו', 'ז', 'ח', 'ט', 'י', 'כ', 'ל', 'מ', 'ם', 'נ', 'ן', 'ס', 'ע',
        'פ', 'צ', 'ק', 'ר', 'ש', 'ת', '"', ':', '.', '+', '-', '±', '=', '/', '0', '1', '2', '3',
        '4', '5', '6', '7', '8', '9',
    ];
    CHARS.iter().copied().map(rasterize_template).collect()
}

fn draw_seg_on_bmp(
    bmp: &mut [u8],
    size: (usize, usize),
    p0: (f32, f32),
    p1: (f32, f32),
    radius: f32,
) {
    let (w, h) = size;
    let (x0, y0) = p0;
    let (x1, y1) = p1;
    let px0 = x0 * (w - 1) as f32;
    let py0 = y0 * (h - 1) as f32;
    let px1 = x1 * (w - 1) as f32;
    let py1 = y1 * (h - 1) as f32;
    let steps = (px1 - px0).hypot(py1 - py0).ceil().max(1.0) as usize * 2;
    let r2 = radius * radius;
    for s in 0..=steps {
        let t = s as f32 / steps as f32;
        let cx = px0 + (px1 - px0) * t;
        let cy = py0 + (py1 - py0) * t;
        let ri = radius.ceil() as isize;
        for dy in -ri..=ri {
            for dx in -ri..=ri {
                if (dx * dx + dy * dy) as f32 <= r2 {
                    let ix = cx.round() as isize + dx;
                    let iy = cy.round() as isize + dy;
                    if ix >= 0 && iy >= 0 && (ix as usize) < w && (iy as usize) < h {
                        bmp[(iy as usize) * w + (ix as usize)] = 1;
                    }
                }
            }
        }
    }
}

fn normalize_crop(binary: &BinaryMask, box_c: &CompBox) -> [u8; NORM_W * NORM_H] {
    let mut out = [0u8; NORM_W * NORM_H];
    let bw = box_c.width() as f64;
    let bh = box_c.height() as f64;
    for ty in 0..NORM_H {
        for tx in 0..NORM_W {
            let sx = box_c.x0 as f64 + ((tx as f64 + 0.5) / NORM_W as f64) * bw;
            let sy = box_c.y0 as f64 + ((ty as f64 + 0.5) / NORM_H as f64) * bh;
            let ix = sx.floor().clamp(box_c.x0 as f64, box_c.x1 as f64) as i32;
            let iy = sy.floor().clamp(box_c.y0 as f64, box_c.y1 as f64) as i32;
            if binary.get(ix, iy) != 0 {
                out[ty * NORM_W + tx] = 1;
            }
        }
    }
    out
}

fn dice_similarity(a: &[u8; NORM_W * NORM_H], b: &[u8; NORM_W * NORM_H]) -> f64 {
    let mut inter = 0usize;
    let mut sum_a = 0usize;
    let mut sum_b = 0usize;
    for i in 0..(NORM_W * NORM_H) {
        inter += (a[i] & b[i]) as usize;
        sum_a += a[i] as usize;
        sum_b += b[i] as usize;
    }
    if sum_a + sum_b == 0 {
        0.0
    } else {
        (2.0 * inter as f64) / ((sum_a + sum_b) as f64)
    }
}

/// Draw crisp clean-room Hebrew/ASCII stroke text onto a `GrayBuffer` (used by synthetic scan tests).
pub fn draw_text_on_gray(buf: &mut GrayBuffer, x: u32, y: u32, text: &str, glyph_h: u32) {
    let gh = glyph_h.max(12) as f32;
    let gw = (gh * 0.72).max(8.0);
    let step = gw + (gh * 0.25).max(3.0);
    let mut cur_x = x as f32;
    let stroke_r = (gh * 0.08).max(1.1);
    for ch in text.chars() {
        if ch == ' ' {
            cur_x += step * 0.7;
            continue;
        }
        let strokes = glyph_strokes(ch);
        for &(x0, y0, x1, y1) in strokes {
            let px0 = cur_x + x0 * gw;
            let py0 = y as f32 + y0 * gh;
            let px1 = cur_x + x1 * gw;
            let py1 = y as f32 + y1 * gh;
            let steps = (px1 - px0).hypot(py1 - py0).ceil().max(1.0) as usize * 2;
            let ri = stroke_r.ceil() as isize;
            for s in 0..=steps {
                let t = s as f32 / steps as f32;
                let cx = px0 + (px1 - px0) * t;
                let cy = py0 + (py1 - py0) * t;
                for dy in -ri..=ri {
                    for dx in -ri..=ri {
                        if ((dx * dx + dy * dy) as f32) <= stroke_r * stroke_r {
                            let ix = cx.round() as isize + dx;
                            let iy = cy.round() as isize + dy;
                            if ix >= 0
                                && iy >= 0
                                && (ix as u32) < buf.width
                                && (iy as u32) < buf.height
                            {
                                buf.set(ix as u32, iy as u32, 10);
                            }
                        }
                    }
                }
            }
        }
        cur_x += step;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::preprocess::{PreprocessConfig, preprocess_raster};

    #[test]
    fn recognizes_clean_room_hebrew_labels_and_scale_without_tesseract() {
        let mut buf = GrayBuffer::new(360, 120, vec![255u8; 360 * 120]).unwrap();
        // Visual LTR plot order: "ד\"ממ" -> "ממ\"ד" and "1:50"
        draw_text_on_gray(&mut buf, 20, 20, "ד\"ממ", 24);
        draw_text_on_gray(&mut buf, 20, 70, "1:50", 24);
        let pre = preprocess_raster(&buf, &PreprocessConfig::default());
        let lines = recognize_template_ocr(&pre.binary);
        assert!(
            !lines.is_empty(),
            "expected at least one OCR line recognized"
        );
        let joined: Vec<&str> = lines.iter().map(|l| l.text.as_str()).collect();
        assert!(
            joined.iter().any(|t| t.contains("ממ\"ד")),
            "expected Hebrew mamad label in {joined:?}"
        );
        assert!(
            extract_scale_hint(&lines).is_some_and(|h| h.denominator == 50),
            "expected 1:50 scale hint from {joined:?}"
        );
        assert_eq!(classify_scan_room_label("ממ''ד"), Some("shelter"));
        assert_eq!(classify_scan_room_label("מבואת ממ\"ד"), Some("corridor"));
        assert_eq!(classify_scan_room_label("חדר רטוב"), Some("bathroom"));
    }

    #[test]
    fn decodes_webp_raster_with_hebrew_label_and_scale_hint() {
        let mut buf = GrayBuffer::new(360, 120, vec![255u8; 360 * 120]).unwrap();
        draw_text_on_gray(&mut buf, 20, 20, "ד\"ממ", 24);
        draw_text_on_gray(&mut buf, 20, 70, "1:50", 24);
        let img = image::GrayImage::from_raw(buf.width, buf.height, buf.data).unwrap();
        let mut webp_bytes = std::io::Cursor::new(Vec::new());
        img.write_to(&mut webp_bytes, image::ImageFormat::WebP)
            .expect("encode synthetic webp");
        let bundle = crate::trace_image_bytes_adaptive(webp_bytes.get_ref(), None)
            .expect("trace synthetic webp");
        assert!(
            bundle
                .trace
                .ocr_texts
                .iter()
                .any(|t| t.text.contains("ממ\"ד")),
            "expected mamad OCR in {:?}",
            bundle.trace.ocr_texts
        );
        assert_eq!(
            bundle.trace.scale_hint.as_ref().map(|h| h.denominator),
            Some(50)
        );
    }
}
