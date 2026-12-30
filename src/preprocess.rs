// Copyright 2026 Nimer Contributors
// SPDX-License-Identifier: Apache-2.0

//! Raster preprocessing, local adaptive thresholding (Sauvola & Bradley-Roth
//! integral images), morphological noise removal, and projection-profile
//! sharpness maximization scanner skew correction.

use crate::types::PreprocessMetrics;
use image::ImageReader;
use serde::{Deserialize, Serialize};
use std::io::Cursor;
use std::path::Path;

/// Error returned during raster decoding or preprocessing.
#[derive(Debug)]
pub enum ScanError {
    Io(std::io::Error),
    Image(image::ImageError),
    InvalidDimensions { width: u32, height: u32 },
    InvalidScale(f64),
}

impl std::fmt::Display for ScanError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(e) => write!(f, "I/O error: {e}"),
            Self::Image(e) => write!(f, "image decode error: {e}"),
            Self::InvalidDimensions { width, height } => {
                write!(f, "invalid raster dimensions: {width}x{height}")
            }
            Self::InvalidScale(s) => write!(f, "invalid px_per_meter scale: {s}"),
        }
    }
}

impl std::error::Error for ScanError {}

impl From<std::io::Error> for ScanError {
    fn from(value: std::io::Error) -> Self {
        Self::Io(value)
    }
}

impl From<image::ImageError> for ScanError {
    fn from(value: image::ImageError) -> Self {
        Self::Image(value)
    }
}

/// 8-bit greyscale image buffer (`0` = black, `255` = white).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GrayBuffer {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
}

impl GrayBuffer {
    pub fn new(width: u32, height: u32, data: Vec<u8>) -> Result<Self, ScanError> {
        let expected = (width as usize).saturating_mul(height as usize);
        if width < 4 || height < 4 || data.len() != expected {
            return Err(ScanError::InvalidDimensions { width, height });
        }
        Ok(Self {
            width,
            height,
            data,
        })
    }

    #[inline]
    pub fn get(&self, x: u32, y: u32) -> u8 {
        self.data[(y as usize) * (self.width as usize) + (x as usize)]
    }

    #[inline]
    pub fn set(&mut self, x: u32, y: u32, val: u8) {
        let w = self.width as usize;
        self.data[(y as usize) * w + (x as usize)] = val;
    }

    /// Loads PNG, JPEG, or TIFF from disk into a `GrayBuffer`, plus optional DPI metadata.
    pub fn from_path_with_dpi(
        path: impl AsRef<Path>,
    ) -> Result<(Self, String, Option<f64>), ScanError> {
        let bytes = std::fs::read(path.as_ref())?;
        Self::from_encoded_bytes_with_dpi(&bytes)
    }

    /// Loads PNG, JPEG, or TIFF from disk into a `GrayBuffer`.
    pub fn from_path(path: impl AsRef<Path>) -> Result<(Self, String), ScanError> {
        let (buf, fmt, _) = Self::from_path_with_dpi(path)?;
        Ok((buf, fmt))
    }

    /// Decodes PNG, JPEG, or TIFF from an in-memory byte slice, also extracting DPI metadata
    /// from PNG `pHYs`, JPEG JFIF `APP0`, or TIFF IFD resolution tags when present.
    pub fn from_encoded_bytes_with_dpi(
        bytes: &[u8],
    ) -> Result<(Self, String, Option<f64>), ScanError> {
        let dpi = extract_image_dpi(bytes);
        let reader = ImageReader::new(Cursor::new(bytes)).with_guessed_format()?;
        let fmt = reader
            .format()
            .map(|f| format!("{f:?}").to_lowercase())
            .unwrap_or_else(|| "raster".to_string());
        let dyn_img = reader.decode()?;
        let luma = dyn_img.into_luma8();
        let (width, height) = luma.dimensions();
        Ok((Self::new(width, height, luma.into_raw())?, fmt, dpi))
    }

    /// Decodes PNG, JPEG, or TIFF from an in-memory byte slice.
    pub fn from_encoded_bytes(bytes: &[u8]) -> Result<(Self, String), ScanError> {
        let (buf, fmt, _) = Self::from_encoded_bytes_with_dpi(bytes)?;
        Ok((buf, fmt))
    }

    /// Encodes this greyscale buffer as PNG bytes.
    pub fn to_png_bytes(&self) -> Result<Vec<u8>, ScanError> {
        let gray = image::GrayImage::from_raw(self.width, self.height, self.data.clone()).ok_or(
            ScanError::InvalidDimensions {
                width: self.width,
                height: self.height,
            },
        )?;
        let mut out = Vec::new();
        gray.write_to(&mut Cursor::new(&mut out), image::ImageFormat::Png)?;
        Ok(out)
    }

    /// Computes median luminance using a 256-bin histogram in O(W*H).
    pub fn median_luma(&self) -> u8 {
        let mut hist = [0usize; 256];
        for &p in &self.data {
            hist[p as usize] += 1;
        }
        let half = self.data.len() / 2;
        let mut acc = 0usize;
        for (val, &count) in hist.iter().enumerate() {
            acc += count;
            if acc >= half {
                return val as u8;
            }
        }
        255
    }

    /// Inverts luminance (`255 - p`) for dark-background blueprints / cyanotypes.
    pub fn inverted(&self) -> Self {
        Self {
            width: self.width,
            height: self.height,
            data: self.data.iter().map(|&p| 255u8.wrapping_sub(p)).collect(),
        }
    }
}

/// Binary foreground mask (`1` = ink foreground, `0` = paper background).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BinaryMask {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
}

impl BinaryMask {
    pub fn new_zero(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            data: vec![0u8; (width as usize) * (height as usize)],
        }
    }

    #[inline]
    pub fn get(&self, x: i32, y: i32) -> u8 {
        if x < 0 || y < 0 || x >= self.width as i32 || y >= self.height as i32 {
            0
        } else {
            self.data[(y as usize) * (self.width as usize) + (x as usize)]
        }
    }

    #[inline]
    pub fn set(&mut self, x: u32, y: u32, val: u8) {
        self.data[(y as usize) * (self.width as usize) + (x as usize)] = u8::from(val != 0);
    }

    pub fn foreground_count(&self) -> usize {
        self.data.iter().filter(|&&v| v != 0).count()
    }
}

/// Local adaptive thresholding algorithm configuration.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum AdaptiveThresholdMethod {
    /// Sauvola local adaptive threshold using integral mean and variance:
    /// `T(x,y) = mean * (1 + k * (std / dynamic_range - 1)) - contrast_floor`.
    Sauvola {
        window_radius: u32,
        k: f64,
        dynamic_range: f64,
        contrast_floor: f64,
    },
    /// Bradley-Roth integral-image local mean threshold:
    /// `T(x,y) = mean * (1 - t)`.
    Bradley { window_radius: u32, t: f64 },
}

impl Default for AdaptiveThresholdMethod {
    fn default() -> Self {
        Self::Sauvola {
            window_radius: 22,
            k: 0.20,
            dynamic_range: 128.0,
            contrast_floor: 8.0,
        }
    }
}

/// Morphological structuring element for binary erosion, dilation, opening, and closing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum StructuringElement {
    /// 4-connected plus-shaped 3x3 kernel.
    Cross3x3,
    /// 8-connected full 3x3 square kernel.
    Square3x3,
    /// Euclidean disk of integer radius `r >= 1`.
    Disk(u32),
}

impl StructuringElement {
    fn offsets(self) -> Vec<(i32, i32)> {
        match self {
            Self::Cross3x3 => vec![(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)],
            Self::Square3x3 => vec![
                (-1, -1),
                (0, -1),
                (1, -1),
                (-1, 0),
                (0, 0),
                (1, 0),
                (-1, 1),
                (0, 1),
                (1, 1),
            ],
            Self::Disk(r) => {
                let ri = r as i32;
                let r2 = ri * ri;
                let mut out = Vec::new();
                for dy in -ri..=ri {
                    for dx in -ri..=ri {
                        if dx * dx + dy * dy <= r2 {
                            out.push((dx, dy));
                        }
                    }
                }
                out
            }
        }
    }
}

/// Configuration for raster preprocessing and scanner skew correction.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PreprocessConfig {
    pub auto_invert_blueprint: bool,
    pub enable_deskew: bool,
    pub max_skew_deg: f64,
    pub threshold: AdaptiveThresholdMethod,
    /// Minimum 8-connected pixel count to retain (removes salt-and-pepper dust speckles
    /// while keeping 1-pixel-thin door swing arcs and window glazing lines intact).
    pub min_component_pixels: usize,
    /// Fill isolated white pinholes inside ink strokes surrounded by at least this many
    /// foreground 8-neighbors (`6..=8`).
    pub pinhole_neighbor_threshold: u8,
}

impl Default for PreprocessConfig {
    fn default() -> Self {
        Self {
            auto_invert_blueprint: true,
            enable_deskew: true,
            max_skew_deg: 12.0,
            threshold: AdaptiveThresholdMethod::default(),
            min_component_pixels: 6,
            pinhole_neighbor_threshold: 6,
        }
    }
}

impl PreprocessConfig {
    /// Returns a `PreprocessConfig` whose adaptive threshold window scales with image DPI
    /// so thick solid walls at high resolution are never hollowed out.
    pub fn for_scale(scale: f64) -> Self {
        let s = scale.clamp(0.25, 8.0);
        let d = Self::default();
        let threshold = match d.threshold {
            AdaptiveThresholdMethod::Sauvola {
                window_radius,
                k,
                dynamic_range,
                contrast_floor,
            } => AdaptiveThresholdMethod::Sauvola {
                window_radius: ((window_radius as f64) * s).round().clamp(12.0, 96.0) as u32,
                k,
                dynamic_range,
                contrast_floor,
            },
            AdaptiveThresholdMethod::Bradley { window_radius, t } => {
                AdaptiveThresholdMethod::Bradley {
                    window_radius: ((window_radius as f64) * s).round().clamp(12.0, 96.0) as u32,
                    t,
                }
            }
        };
        Self {
            auto_invert_blueprint: d.auto_invert_blueprint,
            enable_deskew: d.enable_deskew,
            max_skew_deg: d.max_skew_deg,
            threshold,
            min_component_pixels: ((d.min_component_pixels as f64) * s)
                .round()
                .clamp(4.0, 48.0) as usize,
            pinhole_neighbor_threshold: d.pinhole_neighbor_threshold,
        }
    }
}

/// Output of the preprocessing stage.
#[derive(Debug, Clone)]
pub struct PreprocessOutput {
    pub deskewed_gray: GrayBuffer,
    pub binary: BinaryMask,
    pub metrics: PreprocessMetrics,
}

/// Summed-area table (first and second moments) for O(1) arbitrary-window local statistics.
struct IntegralImages {
    stride: usize,
    sum: Vec<u64>,
    sum_sq: Vec<u64>,
}

impl IntegralImages {
    fn build(gray: &GrayBuffer) -> Self {
        let w = gray.width as usize;
        let h = gray.height as usize;
        let stride = w + 1;
        let mut sum = vec![0u64; stride * (h + 1)];
        let mut sum_sq = vec![0u64; stride * (h + 1)];

        for y in 0..h {
            let mut row_s = 0u64;
            let mut row_sq = 0u64;
            let src_off = y * w;
            let prev_off = y * stride;
            let dst_off = (y + 1) * stride;
            for x in 0..w {
                let v = gray.data[src_off + x] as u64;
                row_s += v;
                row_sq += v * v;
                sum[dst_off + x + 1] = sum[prev_off + x + 1] + row_s;
                sum_sq[dst_off + x + 1] = sum_sq[prev_off + x + 1] + row_sq;
            }
        }
        Self {
            stride,
            sum,
            sum_sq,
        }
    }

    #[inline]
    fn window_mean_std(&self, x0: usize, y0: usize, x1: usize, y1: usize) -> (f64, f64) {
        let a = y0 * self.stride + x0;
        let b = y0 * self.stride + x1;
        let c = y1 * self.stride + x0;
        let d = y1 * self.stride + x1;

        let count = ((x1 - x0) * (y1 - y0)) as f64;
        let s = (self.sum[d] + self.sum[a] - self.sum[b] - self.sum[c]) as f64;
        let sq = (self.sum_sq[d] + self.sum_sq[a] - self.sum_sq[b] - self.sum_sq[c]) as f64;

        let mean = s / count;
        let var = (sq / count - mean * mean).max(0.0);
        (mean, var.sqrt())
    }
}

/// Applies local adaptive thresholding (Sauvola or Bradley-Roth) in O(W*H) using integral images.
pub fn adaptive_threshold(gray: &GrayBuffer, method: AdaptiveThresholdMethod) -> BinaryMask {
    let w = gray.width as usize;
    let h = gray.height as usize;
    let integral = IntegralImages::build(gray);
    let mut out = BinaryMask::new_zero(gray.width, gray.height);

    match method {
        AdaptiveThresholdMethod::Sauvola {
            window_radius,
            k,
            dynamic_range,
            contrast_floor,
        } => {
            let r = window_radius as usize;
            for y in 0..h {
                let y0 = y.saturating_sub(r);
                let y1 = (y + r + 1).min(h);
                for x in 0..w {
                    let x0 = x.saturating_sub(r);
                    let x1 = (x + r + 1).min(w);
                    let (mean, std) = integral.window_mean_std(x0, y0, x1, y1);
                    let thresh = mean * (1.0 + k * (std / dynamic_range - 1.0)) - contrast_floor;
                    let pix = gray.data[y * w + x] as f64;
                    if pix < thresh {
                        out.data[y * w + x] = 1;
                    }
                }
            }
        }
        AdaptiveThresholdMethod::Bradley { window_radius, t } => {
            let r = window_radius as usize;
            for y in 0..h {
                let y0 = y.saturating_sub(r);
                let y1 = (y + r + 1).min(h);
                for x in 0..w {
                    let x0 = x.saturating_sub(r);
                    let x1 = (x + r + 1).min(w);
                    let (mean, _) = integral.window_mean_std(x0, y0, x1, y1);
                    let thresh = mean * (1.0 - t);
                    let pix = gray.data[y * w + x] as f64;
                    if pix < thresh {
                        out.data[y * w + x] = 1;
                    }
                }
            }
        }
    }

    out
}

/// Binary morphological erosion.
pub fn binary_erode(mask: &BinaryMask, se: StructuringElement) -> BinaryMask {
    let offsets = se.offsets();
    let w = mask.width as i32;
    let h = mask.height as i32;
    let mut out = BinaryMask::new_zero(mask.width, mask.height);
    for y in 0..h {
        for x in 0..w {
            let mut all_set = true;
            for &(dx, dy) in &offsets {
                if mask.get(x + dx, y + dy) == 0 {
                    all_set = false;
                    break;
                }
            }
            if all_set {
                out.set(x as u32, y as u32, 1);
            }
        }
    }
    out
}

/// Binary morphological dilation.
pub fn binary_dilate(mask: &BinaryMask, se: StructuringElement) -> BinaryMask {
    let offsets = se.offsets();
    let w = mask.width as i32;
    let h = mask.height as i32;
    let mut out = BinaryMask::new_zero(mask.width, mask.height);
    for y in 0..h {
        for x in 0..w {
            if mask.get(x, y) != 0 {
                for &(dx, dy) in &offsets {
                    let nx = x + dx;
                    let ny = y + dy;
                    if nx >= 0 && ny >= 0 && nx < w && ny < h {
                        out.set(nx as u32, ny as u32, 1);
                    }
                }
            }
        }
    }
    out
}

/// Binary morphological opening (`dilate(erode(mask))`).
pub fn morphological_open(mask: &BinaryMask, se: StructuringElement) -> BinaryMask {
    binary_dilate(&binary_erode(mask, se), se)
}

/// Binary morphological closing (`erode(dilate(mask))`).
pub fn morphological_close(mask: &BinaryMask, se: StructuringElement) -> BinaryMask {
    binary_erode(&binary_dilate(mask, se), se)
}

/// Thin-line-safe salt-and-pepper noise removal:
/// 1. Removes dark pepper noise (8-connected components smaller than `min_component_pixels`,
///    equivalent to area morphological opening that preserves 1px thin arcs & glazing lines).
/// 2. Fills white salt pinholes inside dark strokes without bridging narrow gaps between
///    parallel window glazing lines.
///
/// Returns `(cleaned_mask, modified_pixel_count)`.
pub fn remove_salt_and_pepper(
    mask: &BinaryMask,
    min_component_pixels: usize,
    pinhole_neighbor_threshold: u8,
) -> (BinaryMask, usize) {
    let w = mask.width as usize;
    let h = mask.height as usize;
    let mut cleaned = mask.clone();
    let mut changed = 0usize;

    // Step 1: Area opening to remove isolated foreground pepper speckles.
    if min_component_pixels > 1 {
        let mut visited = vec![false; w * h];
        let mut stack = Vec::new();
        let mut comp = Vec::new();

        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x;
                if cleaned.data[idx] == 0 || visited[idx] {
                    continue;
                }
                visited[idx] = true;
                stack.clear();
                comp.clear();
                stack.push((x, y));

                while let Some((cx, cy)) = stack.pop() {
                    comp.push(cy * w + cx);
                    let x0 = cx.saturating_sub(1);
                    let x1 = (cx + 1).min(w - 1);
                    let y0 = cy.saturating_sub(1);
                    let y1 = (cy + 1).min(h - 1);
                    for ny in y0..=y1 {
                        for nx in x0..=x1 {
                            let nidx = ny * w + nx;
                            if cleaned.data[nidx] != 0 && !visited[nidx] {
                                visited[nidx] = true;
                                stack.push((nx, ny));
                            }
                        }
                    }
                }

                if comp.len() < min_component_pixels {
                    for &cidx in &comp {
                        cleaned.data[cidx] = 0;
                    }
                    changed += comp.len();
                }
            }
        }
    }

    // Step 2: Constrained morphological closing to heal white salt pinholes inside strokes
    // without merging parallel 1px lines separated by >= 2px.
    if (5..=8).contains(&pinhole_neighbor_threshold) {
        let snapshot = cleaned.data.clone();
        for y in 1..h.saturating_sub(1) {
            for x in 1..w.saturating_sub(1) {
                let idx = y * w + x;
                if snapshot[idx] != 0 {
                    continue;
                }
                let neighbors = snapshot[(y - 1) * w + (x - 1)]
                    + snapshot[(y - 1) * w + x]
                    + snapshot[(y - 1) * w + (x + 1)]
                    + snapshot[y * w + (x - 1)]
                    + snapshot[y * w + (x + 1)]
                    + snapshot[(y + 1) * w + (x - 1)]
                    + snapshot[(y + 1) * w + x]
                    + snapshot[(y + 1) * w + (x + 1)];
                if neighbors >= pinhole_neighbor_threshold {
                    cleaned.data[idx] = 1;
                    changed += 1;
                }
            }
        }
    }

    (cleaned, changed)
}

/// Evaluates projection-profile sharpness for foreground sample coordinates rotated by `-angle_rad`.
/// Uses linear (tent-kernel) splatting across adjacent bins so the sharpness objective is smooth
/// at sub-0.02-degree resolution.
fn projection_profile_sharpness(
    points: &[(f64, f64)],
    angle_rad: f64,
    offset: f64,
    hist_h: &mut [f64],
    hist_v: &mut [f64],
) -> f64 {
    hist_h.fill(0.0);
    hist_v.fill(0.0);
    let (sin_a, cos_a) = angle_rad.sin_cos();
    let max_bin = (hist_h.len().saturating_sub(2)) as isize;

    // Rotating image by `-angle_rad` aligns a drawing skewed by `+angle_rad` with the X/Y axes:
    // x' =  x * cos_a + y * sin_a
    // y' = -x * sin_a + y * cos_a
    for &(x, y) in points {
        let xp = x * cos_a + y * sin_a + offset;
        let yp = -x * sin_a + y * cos_a + offset;

        let bx = xp.floor();
        let fx = xp - bx;
        let ix = bx as isize;
        if ix >= 0 && ix <= max_bin {
            let u = ix as usize;
            hist_v[u] += 1.0 - fx;
            hist_v[u + 1] += fx;
        }

        let by = yp.floor();
        let fy = yp - by;
        let iy = by as isize;
        if iy >= 0 && iy <= max_bin {
            let u = iy as usize;
            hist_h[u] += 1.0 - fy;
            hist_h[u + 1] += fy;
        }
    }

    let mut sharpness = 0.0f64;
    for i in 0..hist_h.len() - 1 {
        let dh = hist_h[i + 1] - hist_h[i];
        let dv = hist_v[i + 1] - hist_v[i];
        sharpness += dh * dh + dv * dv;
    }
    sharpness
}

/// Estimates scanner skew angle (in degrees, within `[-max_skew_deg, +max_skew_deg]`)
/// by maximizing orthogonal projection-profile sharpness.
///
/// Positive return angle means the plan is rotated clockwise in image coordinates
/// (`y` down, `x` right), i.e., `x_skew = x * cos(a) - y * sin(a), y_skew = x * sin(a) + y * cos(a)`,
/// and rotating by `-skew_deg` restores axis alignment.
pub fn estimate_skew_angle_deg(mask: &BinaryMask, max_skew_deg: f64) -> f64 {
    let w = mask.width as usize;
    let h = mask.height as usize;
    let cx = 0.5 * (w as f64);
    let cy = 0.5 * (h as f64);

    let fg_total = mask.foreground_count();
    if fg_total < 40 {
        return 0.0;
    }

    // Subsample deterministically if very dense so skew search always finishes in a few milliseconds.
    let target_samples = 60_000usize;
    let stride = (fg_total / target_samples).max(1);
    let mut points = Vec::with_capacity(fg_total / stride + 1);
    let mut seen = 0usize;
    for y in 0..h {
        for x in 0..w {
            if mask.data[y * w + x] != 0 {
                if seen % stride == 0 {
                    points.push((x as f64 - cx, y as f64 - cy));
                }
                seen += 1;
            }
        }
    }

    let diag = ((w * w + h * h) as f64).sqrt().ceil() as usize + 8;
    let offset = 0.5 * (diag as f64);
    let mut hist_h = vec![0.0f64; diag + 2];
    let mut hist_v = vec![0.0f64; diag + 2];

    // Pass 1: Coarse search every 0.25 deg.
    let coarse_step = 0.25f64;
    let steps = ((2.0 * max_skew_deg) / coarse_step).round() as usize;
    let mut coarse_scores = Vec::with_capacity(steps + 1);
    for i in 0..=steps {
        let deg = -max_skew_deg + (i as f64) * coarse_step;
        let score = projection_profile_sharpness(
            &points,
            deg.to_radians(),
            offset,
            &mut hist_h,
            &mut hist_v,
        );
        coarse_scores.push((deg, score));
    }

    // Pick top 3 local peaks from coarse scan for fine search.
    let mut candidates = Vec::new();
    for i in 0..coarse_scores.len() {
        let prev = if i > 0 {
            coarse_scores[i - 1].1
        } else {
            f64::NEG_INFINITY
        };
        let next = if i + 1 < coarse_scores.len() {
            coarse_scores[i + 1].1
        } else {
            f64::NEG_INFINITY
        };
        if coarse_scores[i].1 >= prev && coarse_scores[i].1 >= next {
            candidates.push(coarse_scores[i]);
        }
    }
    candidates.sort_by(|a, b| b.1.total_cmp(&a.1));
    candidates.truncate(3);
    if candidates.is_empty() {
        return 0.0;
    }

    // Pass 2: Fine search at 0.02 deg resolution around top coarse peaks.
    let fine_step = 0.02f64;
    let mut best_deg = candidates[0].0;
    let mut best_score = candidates[0].1;

    for &(center_deg, _) in &candidates {
        let start = (center_deg - 0.30).max(-max_skew_deg);
        let end = (center_deg + 0.30).min(max_skew_deg);
        let n = ((end - start) / fine_step).round() as usize;
        for i in 0..=n {
            let deg = start + (i as f64) * fine_step;
            let score = projection_profile_sharpness(
                &points,
                deg.to_radians(),
                offset,
                &mut hist_h,
                &mut hist_v,
            );
            if score > best_score {
                best_score = score;
                best_deg = deg;
            }
        }
    }

    // Pass 3: Parabolic sub-step refinement around `best_deg`.
    let h_step = 0.01f64;
    if best_deg - h_step >= -max_skew_deg && best_deg + h_step <= max_skew_deg {
        let s_minus = projection_profile_sharpness(
            &points,
            (best_deg - h_step).to_radians(),
            offset,
            &mut hist_h,
            &mut hist_v,
        );
        let s_plus = projection_profile_sharpness(
            &points,
            (best_deg + h_step).to_radians(),
            offset,
            &mut hist_h,
            &mut hist_v,
        );
        let denom = 2.0 * (s_minus - 2.0 * best_score + s_plus);
        if denom < -1e-9 {
            let delta = h_step * (s_minus - s_plus) / denom;
            if delta.abs() <= h_step {
                best_deg += delta;
            }
        }
    }

    // Gate deskew by orthogonal peak ratio vs median coarse sharpness so
    // non-Manhattan wings or isotropic plans are not erroneously rotated.
    if !coarse_scores.is_empty() {
        let mut sorted: Vec<f64> = coarse_scores.iter().map(|&(_, s)| s).collect();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let median_score = sorted[sorted.len() / 2];
        if median_score > 0.0 && best_score < median_score * 1.15 {
            return 0.0;
        }
    }

    best_deg
}

/// Extracts horizontal/vertical resolution in DPI from PNG `pHYs`, JPEG JFIF `APP0`,
/// or TIFF IFD metadata headers without decoding pixel data.
pub fn extract_image_dpi(bytes: &[u8]) -> Option<f64> {
    // 1. PNG `pHYs` chunk (pixels per unit X, pixels per unit Y, unit specifier: 1 = meter)
    if bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) {
        let mut pos = 8usize;
        while pos + 12 <= bytes.len() {
            let len =
                u32::from_be_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]])
                    as usize;
            let kind = &bytes[pos + 4..pos + 8];
            let data_start = pos + 8;
            let data_end = data_start.checked_add(len)?;
            if data_end > bytes.len() {
                break;
            }
            if kind == b"pHYs" && len == 9 {
                let px_x = u32::from_be_bytes([
                    bytes[data_start],
                    bytes[data_start + 1],
                    bytes[data_start + 2],
                    bytes[data_start + 3],
                ]);
                let px_y = u32::from_be_bytes([
                    bytes[data_start + 4],
                    bytes[data_start + 5],
                    bytes[data_start + 6],
                    bytes[data_start + 7],
                ]);
                let unit = bytes[data_start + 8];
                if unit == 1 && px_x > 0 && px_y > 0 {
                    let ppm = 0.5 * (px_x as f64 + px_y as f64);
                    let dpi = ppm * 0.0254;
                    if (10.0..=2400.0).contains(&dpi) {
                        return Some(dpi);
                    }
                }
                break;
            }
            if kind == b"IDAT" || kind == b"IEND" {
                break;
            }
            pos = data_end.checked_add(4)?;
        }
        return None;
    }

    // 2. JPEG JFIF `APP0` marker (units: 1 = dots/inch, 2 = dots/cm)
    if bytes.len() >= 20 && bytes[0] == 0xFF && bytes[1] == 0xD8 {
        let mut pos = 2usize;
        while pos + 4 <= bytes.len() {
            if bytes[pos] != 0xFF {
                break;
            }
            let marker = bytes[pos + 1];
            if marker == 0xDA || marker == 0xD9 {
                break;
            }
            let seg_len = u16::from_be_bytes([bytes[pos + 2], bytes[pos + 3]]) as usize;
            if seg_len < 2 || pos + 2 + seg_len > bytes.len() {
                break;
            }
            if marker == 0xE0 && seg_len >= 14 {
                let d = &bytes[pos + 4..pos + 2 + seg_len];
                if d.starts_with(b"JFIF\0") && d.len() >= 12 {
                    let units = d[7];
                    let x_den = u16::from_be_bytes([d[8], d[9]]) as f64;
                    let y_den = u16::from_be_bytes([d[10], d[11]]) as f64;
                    if x_den > 0.0 && y_den > 0.0 {
                        let mean = 0.5 * (x_den + y_den);
                        let dpi = match units {
                            1 => Some(mean),
                            2 => Some(mean * 2.54),
                            _ => None,
                        };
                        if let Some(v) = dpi.filter(|&v| (10.0..=2400.0).contains(&v)) {
                            return Some(v);
                        }
                    }
                }
            }
            pos += 2 + seg_len;
        }
        return None;
    }

    // 3. TIFF IFD0 `XResolution` (282), `YResolution` (283), `ResolutionUnit` (296)
    if bytes.len() >= 8 {
        let le = match &bytes[0..4] {
            b"II*\0" => true,
            b"MM\0*" => false,
            _ => return None,
        };
        let rd_u16 = |off: usize| -> Option<u16> {
            let b = bytes.get(off..off + 2)?;
            Some(if le {
                u16::from_le_bytes([b[0], b[1]])
            } else {
                u16::from_be_bytes([b[0], b[1]])
            })
        };
        let rd_u32 = |off: usize| -> Option<u32> {
            let b = bytes.get(off..off + 4)?;
            Some(if le {
                u32::from_le_bytes([b[0], b[1], b[2], b[3]])
            } else {
                u32::from_be_bytes([b[0], b[1], b[2], b[3]])
            })
        };
        let rd_rational = |off: usize| -> Option<f64> {
            let num = rd_u32(off)? as f64;
            let den = rd_u32(off + 4)? as f64;
            (den > 0.0).then_some(num / den)
        };
        let ifd_off = rd_u32(4)? as usize;
        let count = rd_u16(ifd_off)? as usize;
        let mut x_res = None;
        let mut y_res = None;
        let mut res_unit = 2u16; // TIFF default: inches
        for i in 0..count {
            let e = ifd_off + 2 + i * 12;
            let Some(tag) = rd_u16(e) else { break };
            let Some(field_type) = rd_u16(e + 2) else {
                break;
            };
            match tag {
                282 if field_type == 5 => {
                    if let Some(val_off) = rd_u32(e + 8) {
                        x_res = rd_rational(val_off as usize);
                    }
                }
                283 if field_type == 5 => {
                    if let Some(val_off) = rd_u32(e + 8) {
                        y_res = rd_rational(val_off as usize);
                    }
                }
                296 if field_type == 3 => {
                    if let Some(u) = rd_u16(e + 8) {
                        res_unit = u;
                    }
                }
                _ => {}
            }
        }
        let raw = match (x_res, y_res) {
            (Some(x), Some(y)) => Some(0.5 * (x + y)),
            (Some(x), None) => Some(x),
            (None, Some(y)) => Some(y),
            _ => None,
        }?;
        let dpi = match res_unit {
            2 => Some(raw),
            3 => Some(raw * 2.54),
            _ => None,
        };
        return dpi.filter(|&v| (10.0..=2400.0).contains(&v));
    }

    None
}

/// Rotates a `GrayBuffer` by `-skew_deg` around its center using bilinear interpolation,
/// filling out-of-bounds corners with `fill_luma`.
pub fn deskew_gray(gray: &GrayBuffer, skew_deg: f64, fill_luma: u8) -> GrayBuffer {
    if skew_deg.abs() < 1e-6 {
        return gray.clone();
    }
    let w = gray.width as usize;
    let h = gray.height as usize;
    let cx = 0.5 * ((w - 1) as f64);
    let cy = 0.5 * ((h - 1) as f64);

    // Output pixel (xd, yd) maps back to input source pixel rotated by `+skew_deg`:
    // xs = cx + (xd - cx) * cos(a) - (yd - cy) * sin(a)
    // ys = cy + (xd - cx) * sin(a) + (yd - cy) * cos(a)
    let (sin_a, cos_a) = skew_deg.to_radians().sin_cos();
    let mut out = vec![fill_luma; w * h];
    let max_x = (w - 1) as f64;
    let max_y = (h - 1) as f64;

    for yd in 0..h {
        let dy = (yd as f64) - cy;
        for xd in 0..w {
            let dx = (xd as f64) - cx;
            let xs = cx + dx * cos_a - dy * sin_a;
            let ys = cy + dx * sin_a + dy * cos_a;

            if xs < 0.0 || ys < 0.0 || xs > max_x || ys > max_y {
                continue;
            }
            let x0 = xs.floor() as usize;
            let y0 = ys.floor() as usize;
            let x1 = (x0 + 1).min(w - 1);
            let y1 = (y0 + 1).min(h - 1);
            let fx = xs - (x0 as f64);
            let fy = ys - (y0 as f64);

            let p00 = gray.data[y0 * w + x0] as f64;
            let p10 = gray.data[y0 * w + x1] as f64;
            let p01 = gray.data[y1 * w + x0] as f64;
            let p11 = gray.data[y1 * w + x1] as f64;

            let top = p00 + fx * (p10 - p00);
            let bot = p01 + fx * (p11 - p01);
            let val = (top + fy * (bot - top)).round().clamp(0.0, 255.0) as u8;
            out[yd * w + xd] = val;
        }
    }

    GrayBuffer {
        width: gray.width,
        height: gray.height,
        data: out,
    }
}

/// Runs the complete raster preprocessing pipeline:
/// 1. Optional dark-blueprint detection & luminance inversion;
/// 2. Initial adaptive threshold + speckle cleanup for skew estimation;
/// 3. Projection-profile sharpness maximization skew detection & bilinear grayscale deskew;
/// 4. Final Sauvola / Bradley local adaptive thresholding + salt-and-pepper noise removal.
pub fn preprocess_raster(gray: &GrayBuffer, config: &PreprocessConfig) -> PreprocessOutput {
    let median = gray.median_luma();
    let inverted_blueprint = config.auto_invert_blueprint && median < 110;
    let working_gray = if inverted_blueprint {
        gray.inverted()
    } else {
        gray.clone()
    };
    let paper_luma = working_gray.median_luma().max(220);

    let initial_bin = adaptive_threshold(&working_gray, config.threshold);
    let (initial_clean, initial_noise) = remove_salt_and_pepper(
        &initial_bin,
        config.min_component_pixels,
        config.pinhole_neighbor_threshold,
    );

    let detected_skew_deg = if config.enable_deskew {
        estimate_skew_angle_deg(&initial_clean, config.max_skew_deg)
    } else {
        0.0
    };

    let (deskewed_gray, binary, noise_pixels_removed) = if detected_skew_deg.abs() >= 0.04 {
        let rotated = deskew_gray(&working_gray, detected_skew_deg, paper_luma);
        let bin = adaptive_threshold(&rotated, config.threshold);
        let (clean, removed) = remove_salt_and_pepper(
            &bin,
            config.min_component_pixels,
            config.pinhole_neighbor_threshold,
        );
        (rotated, clean, removed)
    } else {
        (working_gray, initial_clean, initial_noise)
    };

    let threshold_method = match config.threshold {
        AdaptiveThresholdMethod::Sauvola { .. } => "sauvola_integral".to_string(),
        AdaptiveThresholdMethod::Bradley { .. } => "bradley_integral".to_string(),
    };

    let metrics = PreprocessMetrics {
        width: binary.width,
        height: binary.height,
        detected_skew_deg,
        inverted_blueprint,
        foreground_pixels: binary.foreground_count(),
        noise_pixels_removed,
        threshold_method,
    };

    PreprocessOutput {
        deskewed_gray,
        binary,
        metrics,
    }
}
