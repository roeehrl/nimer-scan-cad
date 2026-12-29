// Copyright 2026 Nimer Contributors
// SPDX-License-Identifier: Apache-2.0

//! Clean-room synthetic architectural raster floor plan generator and end-to-end
//! precision/recall benchmark suite.
//!
//! Generates 100% Apache-2.0 self-rendered ground-truth floor plans (walls in
//! solid, double-line, and hatched styles; L/T/X corners; doors with quarter-circle
//! swing arcs and leaves; windows with triple/quadruple glazing lines; stairs with
//! stringers and direction arrows; closed rooms) degraded with uneven scanner
//! illumination gradients, salt-and-pepper noise, and scanner skew (e.g. 1.5°).

use crate::PipelineConfig;
use crate::preprocess::GrayBuffer;
use crate::trace_grayscale;
use crate::types::{Confidence, Point2, SwingDirection, WallFillStyle};
use serde::{Deserialize, Serialize};
use std::f64::consts::FRAC_PI_2;

/// Deterministic cross-platform SplitMix64 PRNG (zero external dependencies).
#[derive(Debug, Clone)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15),
        }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    fn range_f64(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next_f64()
    }

    fn range_usize(&mut self, lo: usize, hi_inclusive: usize) -> usize {
        if hi_inclusive <= lo {
            return lo;
        }
        lo + ((self.next_u64() as usize) % (hi_inclusive - lo + 1))
    }

    fn next_bool(&mut self) -> bool {
        (self.next_u64() & 1) == 1
    }
}

/// Scanner degradation parameters applied to synthetic raster floor plans.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScannerDegradation {
    /// Applied scanner skew angle in degrees (positive = clockwise rotation in image space).
    pub skew_deg: f64,
    /// Amplitude of smooth 2D illumination shadow across the page (`0..70` luma units).
    pub illumination_gradient: f64,
    /// Uniform paper grain half-amplitude (`0..15` luma units).
    pub paper_grain: f64,
    /// Per-pixel probability of salt-and-pepper scanner speckle noise (`0.0..0.01`).
    pub salt_pepper_prob: f64,
    /// Render as dark-background cyanotype blueprint (`true`) or standard dark-ink-on-paper (`false`).
    pub blueprint_inverted: bool,
}

impl Default for ScannerDegradation {
    fn default() -> Self {
        Self {
            skew_deg: 1.5,
            illumination_gradient: 42.0,
            paper_grain: 6.0,
            salt_pepper_prob: 0.0012,
            blueprint_inverted: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GroundTruthWall {
    pub start_px: Point2,
    pub end_px: Point2,
    pub thickness_px: f64,
    pub fill_style: WallFillStyle,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GroundTruthDoor {
    pub hinge_px: Point2,
    pub latch_px: Point2,
    pub width_px: f64,
    pub swing_direction: SwingDirection,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GroundTruthWindow {
    pub start_px: Point2,
    pub end_px: Point2,
    pub width_px: f64,
    pub glazing_lines: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GroundTruthStair {
    pub start_px: Point2,
    pub end_px: Point2,
    pub width_px: f64,
    pub tread_px: f64,
    pub riser_lines: usize,
    pub has_arrow: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GroundTruthRoom {
    pub center_px: Point2,
    pub clear_area_m2: f64,
}

/// Ground-truth specification of a synthetically generated architectural floor plan.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SyntheticGroundTruth {
    pub seed: u64,
    pub width: u32,
    pub height: u32,
    pub px_per_meter: f64,
    pub applied_skew_deg: f64,
    pub blueprint_inverted: bool,
    pub walls: Vec<GroundTruthWall>,
    pub doors: Vec<GroundTruthDoor>,
    pub windows: Vec<GroundTruthWindow>,
    pub stairs: Vec<GroundTruthStair>,
    pub rooms: Vec<GroundTruthRoom>,
}

/// Generated synthetic raster image paired with its exact parametric ground truth.
#[derive(Debug, Clone)]
pub struct SyntheticSample {
    pub image: GrayBuffer,
    pub ground_truth: SyntheticGroundTruth,
}

// ============================================================================
// High-Precision Anti-Aliased Software Canvas (Unskewed -> Skewed + Degraded)
// ============================================================================

struct FloatCanvas {
    width: usize,
    height: usize,
    /// Ink coverage in `[0.0, 1.0]` (`0.0` = clean paper, `1.0` = solid dark ink).
    ink: Vec<f32>,
}

impl FloatCanvas {
    fn new(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            ink: vec![0.0; width * height],
        }
    }

    fn draw_segment(&mut self, a: Point2, b: Point2, thickness: f64, square_cap: bool) {
        let half = 0.5 * thickness;
        let pad = half + 2.0;
        let min_x = (a.x.min(b.x) - pad).floor().max(0.0) as usize;
        let max_x = (a.x.max(b.x) + pad).ceil().min((self.width - 1) as f64) as usize;
        let min_y = (a.y.min(b.y) - pad).floor().max(0.0) as usize;
        let max_y = (a.y.max(b.y) + pad).ceil().min((self.height - 1) as f64) as usize;

        let dx = b.x - a.x;
        let dy = b.y - a.y;
        let len = (dx * dx + dy * dy).sqrt();
        if len < 1e-6 {
            return;
        }
        let ux = dx / len;
        let uy = dy / len;

        for y in min_y..=max_y {
            let py = y as f64;
            for x in min_x..=max_x {
                let px = x as f64;
                let rx = px - a.x;
                let ry = py - a.y;
                let along = rx * ux + ry * uy;
                let perp = (-rx * uy + ry * ux).abs();

                let dist = if square_cap {
                    let over_along = if along < 0.0 {
                        -along
                    } else if along > len {
                        along - len
                    } else {
                        0.0
                    };
                    let over_perp = (perp - half).max(0.0);
                    if over_along == 0.0 {
                        perp - half
                    } else {
                        over_along.hypot(over_perp)
                    }
                } else {
                    let clamped = along.clamp(0.0, len);
                    let cx = a.x + clamped * ux;
                    let cy = a.y + clamped * uy;
                    ((px - cx).hypot(py - cy)) - half
                };

                // Smooth 1px anti-aliased edge ramp.
                let cov = (0.5 - dist).clamp(0.0, 1.0) as f32;
                if cov > 0.0 {
                    let idx = y * self.width + x;
                    self.ink[idx] = self.ink[idx].max(cov);
                }
            }
        }
    }

    fn clear_rect_rotated(&mut self, a: Point2, b: Point2, clear_thickness: f64) {
        let half = 0.5 * clear_thickness;
        let pad = half + 2.0;
        let min_x = (a.x.min(b.x) - pad).floor().max(0.0) as usize;
        let max_x = (a.x.max(b.x) + pad).ceil().min((self.width - 1) as f64) as usize;
        let min_y = (a.y.min(b.y) - pad).floor().max(0.0) as usize;
        let max_y = (a.y.max(b.y) + pad).ceil().min((self.height - 1) as f64) as usize;

        let dx = b.x - a.x;
        let dy = b.y - a.y;
        let len = (dx * dx + dy * dy).sqrt();
        if len < 1e-6 {
            return;
        }
        let ux = dx / len;
        let uy = dy / len;

        for y in min_y..=max_y {
            let py = y as f64;
            for x in min_x..=max_x {
                let px = x as f64;
                let rx = px - a.x;
                let ry = py - a.y;
                let along = rx * ux + ry * uy;
                let perp = (-rx * uy + ry * ux).abs();
                if along >= 0.0 && along <= len && perp <= half {
                    self.ink[y * self.width + x] = 0.0;
                }
            }
        }
    }

    fn draw_arc(
        &mut self,
        center: Point2,
        radius: f64,
        start_angle: f64,
        sweep_signed: f64,
        thickness: f64,
    ) {
        let steps = ((radius * sweep_signed.abs() * 1.5).ceil() as usize).max(24);
        let mut prev = Point2::new(
            center.x + radius * start_angle.cos(),
            center.y + radius * start_angle.sin(),
        );
        for i in 1..=steps {
            let ang = start_angle + sweep_signed * ((i as f64) / (steps as f64));
            let cur = Point2::new(center.x + radius * ang.cos(), center.y + radius * ang.sin());
            self.draw_segment(prev, cur, thickness, false);
            prev = cur;
        }
    }

    fn draw_wall(&mut self, a: Point2, b: Point2, thickness: f64, style: WallFillStyle) {
        match style {
            WallFillStyle::SolidFilled => {
                self.draw_segment(a, b, thickness, true);
            }
            WallFillStyle::DoubleLine | WallFillStyle::Hatched => {
                let dx = b.x - a.x;
                let dy = b.y - a.y;
                let len = (dx * dx + dy * dy).sqrt();
                if len < 1e-6 {
                    return;
                }
                let ux = dx / len;
                let uy = dy / len;
                let nx = -uy;
                let ny = ux;
                let stroke = 2.0f64;
                let off = 0.5 * (thickness - stroke);

                // Clear interior first so corner overlaps of hollow double-line walls have clean joints.
                self.clear_rect_rotated(a, b, (thickness - 2.0 * stroke).max(1.0));

                let a1 = Point2::new(a.x + nx * off, a.y + ny * off);
                let b1 = Point2::new(b.x + nx * off, b.y + ny * off);
                let a2 = Point2::new(a.x - nx * off, a.y - ny * off);
                let b2 = Point2::new(b.x - nx * off, b.y - ny * off);
                self.draw_segment(a1, b1, stroke, true);
                self.draw_segment(a2, b2, stroke, true);
                // End caps
                self.draw_segment(a1, a2, stroke, false);
                self.draw_segment(b1, b2, stroke, false);

                if style == WallFillStyle::Hatched {
                    let step = 12.0f64;
                    let mut s = step;
                    while s + off < len - 4.0 {
                        let p1 = Point2::new(
                            a.x + ux * (s - 0.6 * off) - nx * off,
                            a.y + uy * (s - 0.6 * off) - ny * off,
                        );
                        let p2 = Point2::new(
                            a.x + ux * (s + 0.6 * off) + nx * off,
                            a.y + uy * (s + 0.6 * off) + ny * off,
                        );
                        self.draw_segment(p1, p2, 1.4, false);
                        s += step;
                    }
                }
            }
        }
    }

    /// Cuts a clean door opening along wall `(wa -> wb)` at `[offset, offset + door_width]`
    /// and renders the door leaf + quarter-circle swing arc.
    #[allow(clippy::too_many_arguments)]
    fn place_door_on_wall(
        &mut self,
        wa: Point2,
        wb: Point2,
        wall_thick: f64,
        offset: f64,
        door_width: f64,
        normal_side: f64,
        hinge_at_first: bool,
    ) -> GroundTruthDoor {
        let len = wa.dist(wb);
        let ux = (wb.x - wa.x) / len;
        let uy = (wb.y - wa.y) / len;
        let nx = -uy * normal_side;
        let ny = ux * normal_side;

        let p0 = Point2::new(wa.x + ux * offset, wa.y + uy * offset);
        let p1 = Point2::new(
            wa.x + ux * (offset + door_width),
            wa.y + uy * (offset + door_width),
        );

        // Cut clean opening across the full wall thickness + 2px margin, and cap hollow ends.
        self.clear_rect_rotated(p0, p1, wall_thick + 3.0);
        let half_w = 0.5 * (wall_thick - 1.8).max(1.0);
        self.draw_segment(
            Point2::new(p0.x - nx * half_w, p0.y - ny * half_w),
            Point2::new(p0.x + nx * half_w, p0.y + ny * half_w),
            2.0,
            false,
        );
        self.draw_segment(
            Point2::new(p1.x - nx * half_w, p1.y - ny * half_w),
            Point2::new(p1.x + nx * half_w, p1.y + ny * half_w),
            2.0,
            false,
        );

        let (hinge, latch) = if hinge_at_first { (p0, p1) } else { (p1, p0) };
        let tip = Point2::new(hinge.x + nx * door_width, hinge.y + ny * door_width);

        // Draw door leaf from hinge to open tip.
        self.draw_segment(hinge, tip, 2.0, false);

        // Draw quarter-circle swing arc from `tip` to `latch` around `hinge`.
        let ang_tip = (tip.y - hinge.y).atan2(tip.x - hinge.x);
        let ang_latch = (latch.y - hinge.y).atan2(latch.x - hinge.x);
        let mut sweep = ang_latch - ang_tip;
        while sweep > std::f64::consts::PI {
            sweep -= std::f64::consts::TAU;
        }
        while sweep < -std::f64::consts::PI {
            sweep += std::f64::consts::TAU;
        }
        self.draw_arc(hinge, door_width, ang_tip, sweep, 1.9);

        let vx_c = latch.x - hinge.x;
        let vy_c = latch.y - hinge.y;
        let vx_o = tip.x - hinge.x;
        let vy_o = tip.y - hinge.y;
        let swing_direction = if vx_c * vy_o - vy_c * vx_o >= 0.0 {
            SwingDirection::CounterClockwise
        } else {
            SwingDirection::Clockwise
        };

        GroundTruthDoor {
            hinge_px: hinge,
            latch_px: latch,
            width_px: door_width,
            swing_direction,
        }
    }

    /// Cuts a window opening along wall `(wa -> wb)` and renders 3 or 4 thin parallel glazing lines.
    fn place_window_on_wall(
        &mut self,
        wa: Point2,
        wb: Point2,
        wall_thick: f64,
        offset: f64,
        win_width: f64,
        glazing_lines: usize,
    ) -> GroundTruthWindow {
        let len = wa.dist(wb);
        let ux = (wb.x - wa.x) / len;
        let uy = (wb.y - wa.y) / len;
        let nx = -uy;
        let ny = ux;

        let p0 = Point2::new(wa.x + ux * offset, wa.y + uy * offset);
        let p1 = Point2::new(
            wa.x + ux * (offset + win_width),
            wa.y + uy * (offset + win_width),
        );

        self.clear_rect_rotated(p0, p1, wall_thick + 3.0);

        let lines = glazing_lines.clamp(3, 4);
        let outer = 0.5 * (wall_thick - 2.0).max(8.0);
        // End jamb caps
        self.draw_segment(
            Point2::new(p0.x - nx * outer, p0.y - ny * outer),
            Point2::new(p0.x + nx * outer, p0.y + ny * outer),
            1.8,
            false,
        );
        self.draw_segment(
            Point2::new(p1.x - nx * outer, p1.y - ny * outer),
            Point2::new(p1.x + nx * outer, p1.y + ny * outer),
            1.8,
            false,
        );

        for k in 0..lines {
            let frac = -1.0 + 2.0 * ((k as f64) / ((lines - 1) as f64));
            let off = frac * outer;
            let a = Point2::new(p0.x + nx * off, p0.y + ny * off);
            let b = Point2::new(p1.x + nx * off, p1.y + ny * off);
            self.draw_segment(a, b, 1.5, false);
        }

        GroundTruthWindow {
            start_px: p0,
            end_px: p1,
            width_px: win_width,
            glazing_lines: lines,
        }
    }

    /// Renders a freestanding flight of stairs inside a room with stringers, equidistant treads,
    /// and optional central walking-line direction arrow.
    fn draw_stair(
        &mut self,
        start: Point2,
        flight_dir: Point2,
        stair_width: f64,
        tread_depth: f64,
        riser_lines: usize,
        has_arrow: bool,
    ) -> GroundTruthStair {
        let len = (riser_lines.saturating_sub(1) as f64) * tread_depth;
        let end = Point2::new(start.x + flight_dir.x * len, start.y + flight_dir.y * len);
        let tx = -flight_dir.y;
        let ty = flight_dir.x;
        let half_w = 0.5 * stair_width;

        // Left & right stringers
        let l0 = Point2::new(start.x - tx * half_w, start.y - ty * half_w);
        let l1 = Point2::new(end.x - tx * half_w, end.y - ty * half_w);
        let r0 = Point2::new(start.x + tx * half_w, start.y + ty * half_w);
        let r1 = Point2::new(end.x + tx * half_w, end.y + ty * half_w);
        self.draw_segment(l0, l1, 1.8, false);
        self.draw_segment(r0, r1, 1.8, false);

        // Equidistant parallel treads
        for i in 0..riser_lines {
            let s = (i as f64) * tread_depth;
            let c = Point2::new(start.x + flight_dir.x * s, start.y + flight_dir.y * s);
            let p_left = Point2::new(c.x - tx * half_w, c.y - ty * half_w);
            let p_right = Point2::new(c.x + tx * half_w, c.y + ty * half_w);
            self.draw_segment(p_left, p_right, 1.7, false);
        }

        if has_arrow {
            let arrow_start = Point2::new(
                start.x + flight_dir.x * (0.3 * tread_depth),
                start.y + flight_dir.y * (0.3 * tread_depth),
            );
            let arrow_tip = Point2::new(
                end.x - flight_dir.x * (0.15 * tread_depth),
                end.y - flight_dir.y * (0.15 * tread_depth),
            );
            self.draw_segment(arrow_start, arrow_tip, 1.5, false);
            let barb_back = (0.85 * tread_depth).max(8.0);
            let barb_side = (0.22 * stair_width).max(7.0);
            let b_left = Point2::new(
                arrow_tip.x - flight_dir.x * barb_back - tx * barb_side,
                arrow_tip.y - flight_dir.y * barb_back - ty * barb_side,
            );
            let b_right = Point2::new(
                arrow_tip.x - flight_dir.x * barb_back + tx * barb_side,
                arrow_tip.y - flight_dir.y * barb_back + ty * barb_side,
            );
            self.draw_segment(arrow_tip, b_left, 1.6, false);
            self.draw_segment(arrow_tip, b_right, 1.6, false);
        }

        GroundTruthStair {
            start_px: start,
            end_px: end,
            width_px: stair_width,
            tread_px: tread_depth,
            riser_lines,
            has_arrow,
        }
    }

    /// Applies scanner skew rotation, 2D uneven illumination gradient, paper grain,
    /// salt-and-pepper noise, and optional dark-blueprint inversion.
    fn rasterize_with_degradation(
        &self,
        rng: &mut SplitMix64,
        deg: &ScannerDegradation,
    ) -> GrayBuffer {
        let w = self.width;
        let h = self.height;
        let cx = 0.5 * ((w - 1) as f64);
        let cy = 0.5 * ((h - 1) as f64);

        //Skewed output pixel `(xo, yo)` samples unskewed canvas at `R(-skew_deg) * (xo - c) + c`:
        let (sin_a, cos_a) = deg.skew_deg.to_radians().sin_cos();
        let max_x = (w - 1) as f64;
        let max_y = (h - 1) as f64;

        let grad_dir_x = rng.range_f64(-1.0, 1.0);
        let grad_dir_y = rng.range_f64(-1.0, 1.0);
        let grad_norm = grad_dir_x.hypot(grad_dir_y).max(1e-3);
        let gx = grad_dir_x / grad_norm;
        let gy = grad_dir_y / grad_norm;

        let mut data = vec![240u8; w * h];

        for yo in 0..h {
            let dy = (yo as f64) - cy;
            let yn = (yo as f64) / (h as f64) - 0.5;
            for xo in 0..w {
                let dx = (xo as f64) - cx;
                let xn = (xo as f64) / (w as f64) - 0.5;

                // Inverse rotation to sample unskewed canvas with bilinear filtering.
                let xs = cx + dx * cos_a + dy * sin_a;
                let ys = cy - dx * sin_a + dy * cos_a;

                let ink_cov = if xs >= 0.0 && ys >= 0.0 && xs <= max_x && ys <= max_y {
                    let x0 = xs.floor() as usize;
                    let y0 = ys.floor() as usize;
                    let x1 = (x0 + 1).min(w - 1);
                    let y1 = (y0 + 1).min(h - 1);
                    let fx = (xs - (x0 as f64)) as f32;
                    let fy = (ys - (y0 as f64)) as f32;
                    let c00 = self.ink[y0 * w + x0];
                    let c10 = self.ink[y0 * w + x1];
                    let c01 = self.ink[y1 * w + x0];
                    let c11 = self.ink[y1 * w + x1];
                    let top = c00 + fx * (c10 - c00);
                    let bot = c01 + fx * (c11 - c01);
                    (top + fy * (bot - top)).clamp(0.0, 1.0) as f64
                } else {
                    0.0
                };

                // Smooth illumination gradient across the page (`~190..248`).
                let illum = 236.0 + deg.illumination_gradient * (gx * xn + gy * yn);
                let grain = rng.range_f64(-deg.paper_grain, deg.paper_grain);
                let paper = (illum + grain).clamp(155.0, 252.0);
                let ink_dark = (26.0 + 0.10 * (paper - 200.0) + grain * 0.5).clamp(10.0, 65.0);

                let mut luma = paper * (1.0 - ink_cov) + ink_dark * ink_cov;

                // Salt-and-pepper scanner noise.
                let sp = rng.next_f64();
                if sp < 0.5 * deg.salt_pepper_prob {
                    luma = rng.range_f64(8.0, 35.0); // dark pepper speckle
                } else if sp < deg.salt_pepper_prob {
                    luma = rng.range_f64(235.0, 255.0); // white salt pinhole
                }

                let mut byte = luma.round().clamp(0.0, 255.0) as u8;
                if deg.blueprint_inverted {
                    byte = 255u8.wrapping_sub(byte);
                }
                data[yo * w + xo] = byte;
            }
        }

        GrayBuffer {
            width: w as u32,
            height: h as u32,
            data,
        }
    }
}

/// Generates a deterministic parametric floor plan and degrades it as a realistic scanner raster.
pub fn generate_synthetic_plan(
    seed: u64,
    degradation_override: Option<ScannerDegradation>,
) -> SyntheticSample {
    let mut rng = SplitMix64::new(seed);
    let px_per_meter = 50.0f64;
    let width = 920usize;
    let height = 740usize;
    let mut canvas = FloatCanvas::new(width, height);

    // Cycle across all three architectural wall styles across seeds!
    let ext_style = match seed % 3 {
        0 => WallFillStyle::SolidFilled,
        1 => WallFillStyle::DoubleLine,
        _ => WallFillStyle::Hatched,
    };
    let int_style = if seed % 2 == 0 {
        WallFillStyle::SolidFilled
    } else {
        WallFillStyle::DoubleLine
    };

    let ext_thick = match ext_style {
        WallFillStyle::SolidFilled => rng.range_f64(13.0, 16.0),
        WallFillStyle::DoubleLine => rng.range_f64(14.0, 17.0),
        WallFillStyle::Hatched => rng.range_f64(16.0, 19.0),
    };
    let int_thick = match int_style {
        WallFillStyle::SolidFilled => rng.range_f64(8.5, 11.0),
        _ => rng.range_f64(10.0, 13.0),
    };

    // Outer building envelope corners (in unskewed sheet pixels).
    let x0 = rng.range_f64(110.0, 145.0).round();
    let x1 = rng.range_f64(765.0, 810.0).round();
    let y0 = rng.range_f64(100.0, 130.0).round();
    let y1 = rng.range_f64(595.0, 635.0).round();

    // Interior vertical & horizontal partitions creating 3 rooms (left main hall with stairs,
    // top-right bedroom, bottom-right study/kitchen -> 4 L-corners + 3 T-junctions!).
    let x_mid = (x0 + (x1 - x0) * rng.range_f64(0.50, 0.57)).round();
    let y_mid = (y0 + (y1 - y0) * rng.range_f64(0.46, 0.54)).round();

    let nw = Point2::new(x0, y0);
    let ne = Point2::new(x1, y0);
    let se = Point2::new(x1, y1);
    let sw = Point2::new(x0, y1);
    let top_m = Point2::new(x_mid, y0);
    let bot_m = Point2::new(x_mid, y1);
    let mid_c = Point2::new(x_mid, y_mid);
    let mid_e = Point2::new(x1, y_mid);

    let mut gt_walls = vec![
        GroundTruthWall {
            start_px: nw,
            end_px: ne,
            thickness_px: ext_thick,
            fill_style: ext_style,
        },
        GroundTruthWall {
            start_px: ne,
            end_px: se,
            thickness_px: ext_thick,
            fill_style: ext_style,
        },
        GroundTruthWall {
            start_px: sw,
            end_px: se,
            thickness_px: ext_thick,
            fill_style: ext_style,
        },
        GroundTruthWall {
            start_px: nw,
            end_px: sw,
            thickness_px: ext_thick,
            fill_style: ext_style,
        },
        GroundTruthWall {
            start_px: top_m,
            end_px: bot_m,
            thickness_px: int_thick,
            fill_style: int_style,
        },
        GroundTruthWall {
            start_px: mid_c,
            end_px: mid_e,
            thickness_px: int_thick,
            fill_style: int_style,
        },
    ];

    // Draw interior walls first, then exterior envelope so exterior corners cap cleanly.
    for w in gt_walls.iter().rev() {
        canvas.draw_wall(w.start_px, w.end_px, w.thickness_px, w.fill_style);
    }

    // Re-clean hollow intersections at T-junctions if double-line.
    let _ = &mut gt_walls;

    let mut gt_doors = Vec::new();
    let mut gt_windows = Vec::new();

    // 1. Front entry door on South wall (left hall span `x0..x_mid`), swinging inward (`-y`).
    let entry_w = rng.range_f64(44.0, 50.0).round();
    let entry_off = ((x_mid - x0 - entry_w) * rng.range_f64(0.35, 0.58)).round();
    gt_doors.push(canvas.place_door_on_wall(
        sw,
        se,
        ext_thick,
        entry_off,
        entry_w,
        -1.0,
        rng.next_bool(),
    ));

    // 2. Bedroom door on vertical partition `top_m -> bot_m` in upper half (`y0..y_mid`), swinging East (`+x`).
    let bed_door_w = rng.range_f64(40.0, 46.0).round();
    let bed_door_off = ((y_mid - y0 - bed_door_w) * rng.range_f64(0.38, 0.62)).round();
    gt_doors.push(canvas.place_door_on_wall(
        top_m,
        bot_m,
        int_thick,
        bed_door_off,
        bed_door_w,
        -1.0,
        true,
    ));

    // 3. Lower-right room door on vertical partition `top_m -> bot_m` in lower half (`y_mid..y1`).
    let study_door_w = rng.range_f64(40.0, 45.0).round();
    let study_door_off =
        (y_mid - y0 + (y1 - y_mid - study_door_w) * rng.range_f64(0.38, 0.62)).round();
    gt_doors.push(canvas.place_door_on_wall(
        top_m,
        bot_m,
        int_thick,
        study_door_off,
        study_door_w,
        -1.0,
        false,
    ));

    // Windows (3 or 4 parallel thin glazing lines):
    // W1: North wall left hall (`x0..x_mid`)
    let win1_w = rng.range_f64(64.0, 86.0).round();
    let win1_off = (0.5 * (x_mid - x0 - win1_w)).round();
    let glaz1 = rng.range_usize(3, 4);
    gt_windows.push(canvas.place_window_on_wall(nw, ne, ext_thick, win1_off, win1_w, glaz1));

    // W2: North wall right bedroom (`x_mid..x1`)
    let win2_w = rng.range_f64(60.0, 80.0).round();
    let win2_off = ((x_mid - x0) + 0.5 * (x1 - x_mid - win2_w)).round();
    let glaz2 = if glaz1 == 3 { 4 } else { 3 };
    gt_windows.push(canvas.place_window_on_wall(nw, ne, ext_thick, win2_off, win2_w, glaz2));

    // W3: East wall lower room (`y_mid..y1`)
    let win3_w = rng.range_f64(58.0, 76.0).round();
    let win3_off = ((y_mid - y0) + 0.5 * (y1 - y_mid - win3_w)).round();
    gt_windows.push(canvas.place_window_on_wall(ne, se, ext_thick, win3_off, win3_w, 3));

    // Stair flight freestanding inside the left main hall (well clear of walls and entry door swing!).
    let stair_w = rng.range_f64(50.0, 60.0).round();
    let tread_d = rng.range_f64(13.0, 15.0).round();
    let risers = rng.range_usize(7, 9);
    let stair_x = (x0 + 0.5 * ext_thick + 46.0 + 0.5 * stair_w).round();
    let stair_y_start = (y0 + 0.5 * ext_thick + 55.0).round();
    let gt_stair = canvas.draw_stair(
        Point2::new(stair_x, stair_y_start),
        Point2::new(0.0, 1.0),
        stair_w,
        tread_d,
        risers,
        true,
    );

    // Compute exact clear interior room areas (accounting for half wall thicknesses).
    let left_clear_w = (x_mid - x0) - 0.5 * ext_thick - 0.5 * int_thick;
    let left_clear_h = (y1 - y0) - ext_thick;
    let right_clear_w = (x1 - x_mid) - 0.5 * ext_thick - 0.5 * int_thick;
    let top_right_h = (y_mid - y0) - 0.5 * ext_thick - 0.5 * int_thick;
    let bot_right_h = (y1 - y_mid) - 0.5 * ext_thick - 0.5 * int_thick;
    let ppm2 = px_per_meter * px_per_meter;

    let gt_rooms = vec![
        GroundTruthRoom {
            center_px: Point2::new(0.5 * (x0 + x_mid), 0.5 * (y0 + y1)),
            clear_area_m2: (left_clear_w * left_clear_h) / ppm2,
        },
        GroundTruthRoom {
            center_px: Point2::new(0.5 * (x_mid + x1), 0.5 * (y0 + y_mid)),
            clear_area_m2: (right_clear_w * top_right_h) / ppm2,
        },
        GroundTruthRoom {
            center_px: Point2::new(0.5 * (x_mid + x1), 0.5 * (y_mid + y1)),
            clear_area_m2: (right_clear_w * bot_right_h) / ppm2,
        },
    ];

    let degradation = degradation_override.unwrap_or_else(|| {
        // Default varied scanner degradation centered around ~1.5 deg skew!
        let sign = if seed % 2 == 0 { 1.0 } else { -1.0 };
        let mag = if seed == 0 {
            1.5
        } else {
            1.1 + 0.8 * ((seed % 5) as f64 / 4.0)
        };
        ScannerDegradation {
            skew_deg: sign * mag,
            illumination_gradient: 42.0,
            paper_grain: 5.5,
            salt_pepper_prob: 0.0012,
            blueprint_inverted: seed % 7 == 6,
        }
    });

    let image = canvas.rasterize_with_degradation(&mut rng, &degradation);

    let ground_truth = SyntheticGroundTruth {
        seed,
        width: width as u32,
        height: height as u32,
        px_per_meter,
        applied_skew_deg: degradation.skew_deg,
        blueprint_inverted: degradation.blueprint_inverted,
        walls: gt_walls,
        doors: gt_doors,
        windows: gt_windows,
        stairs: vec![gt_stair],
        rooms: gt_rooms,
    };

    SyntheticSample {
        image,
        ground_truth,
    }
}

// ============================================================================
// End-to-End Precision / Recall & Safety Rule Benchmark Evaluator
// ============================================================================

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct CategoryCounts {
    pub true_positives: usize,
    pub false_positives: usize,
    pub false_negatives: usize,
}

impl CategoryCounts {
    pub fn precision(&self) -> f64 {
        let denom = self.true_positives + self.false_positives;
        if denom == 0 {
            1.0
        } else {
            (self.true_positives as f64) / (denom as f64)
        }
    }

    pub fn recall(&self) -> f64 {
        let denom = self.true_positives + self.false_negatives;
        if denom == 0 {
            1.0
        } else {
            (self.true_positives as f64) / (denom as f64)
        }
    }

    pub fn f1(&self) -> f64 {
        let p = self.precision();
        let r = self.recall();
        if p + r < 1e-9 {
            0.0
        } else {
            2.0 * p * r / (p + r)
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CategoryMetrics {
    pub true_positives: usize,
    pub false_positives: usize,
    pub false_negatives: usize,
    pub precision: f64,
    pub recall: f64,
    pub f1: f64,
}

impl From<CategoryCounts> for CategoryMetrics {
    fn from(c: CategoryCounts) -> Self {
        Self {
            true_positives: c.true_positives,
            false_positives: c.false_positives,
            false_negatives: c.false_negatives,
            precision: c.precision(),
            recall: c.recall(),
            f1: c.f1(),
        }
    }
}

/// Complete aggregate benchmark report across `plan_count` synthetic raster scans.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkSummary {
    pub plan_count: usize,
    pub mean_deskew_error_deg: f64,
    pub max_deskew_error_deg: f64,
    pub walls: CategoryMetrics,
    pub doors: CategoryMetrics,
    pub windows: CategoryMetrics,
    pub stairs: CategoryMetrics,
    pub rooms: CategoryMetrics,
    pub mean_wall_thickness_mae_px: f64,
    pub mean_door_width_mae_px: f64,
    pub mean_room_area_rel_error: f64,
    pub safety_rule_violations: usize,
}

fn seg_match_distance(a0: Point2, a1: Point2, b0: Point2, b1: Point2) -> f64 {
    let direct = 0.5 * (a0.dist(b0) + a1.dist(b1));
    let swapped = 0.5 * (a0.dist(b1) + a1.dist(b0));
    direct.min(swapped)
}

fn point_in_polygon(pt: Point2, poly: &[Point2]) -> bool {
    if poly.len() < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = poly.len() - 1;
    for i in 0..poly.len() {
        let pi = poly[i];
        let pj = poly[j];
        let intersects = ((pi.y > pt.y) != (pj.y > pt.y))
            && (pt.x < (pj.x - pi.x) * (pt.y - pi.y) / (pj.y - pi.y + 1e-12) + pi.x);
        if intersects {
            inside = !inside;
        }
        j = i;
    }
    inside
}

/// Runs the full tracer & recognizer across `count` diverse synthetic degraded floor plans
/// (`seed = 0..count`) and computes precision/recall, dimensional accuracy, and safety audit.
pub fn run_synthetic_benchmark(count: usize, config: &PipelineConfig) -> BenchmarkSummary {
    let n_plans = count.max(1);
    let mut wall_counts = CategoryCounts::default();
    let mut door_counts = CategoryCounts::default();
    let mut win_counts = CategoryCounts::default();
    let mut stair_counts = CategoryCounts::default();
    let mut room_counts = CategoryCounts::default();

    let mut deskew_errors = Vec::with_capacity(n_plans);
    let mut wall_thick_errs = Vec::new();
    let mut door_width_errs = Vec::new();
    let mut room_area_rel_errs = Vec::new();
    let mut safety_violations = 0usize;

    for i in 0..n_plans {
        let sample = generate_synthetic_plan(i as u64, None);
        let gt = &sample.ground_truth;
        let bundle = trace_grayscale(&sample.image, Some(gt.px_per_meter), "png", config);
        let tr = &bundle.trace;

        // 1. Deskew accuracy
        let skew_err = (tr.preprocess.detected_skew_deg - gt.applied_skew_deg).abs();
        deskew_errors.push(skew_err);

        // 2. Safety rule verification on every traced element!
        for w in &tr.walls {
            if w.source != "scan"
                || !w.requires_user_confirmation
                || (w.confidence == Confidence::Low && w.usable_for_measurement)
            {
                safety_violations += 1;
            }
        }
        for d in &tr.doors {
            if d.source != "scan"
                || !d.requires_user_confirmation
                || (d.confidence == Confidence::Low && d.usable_for_measurement)
            {
                safety_violations += 1;
            }
        }
        for win in &tr.windows {
            if win.source != "scan"
                || !win.requires_user_confirmation
                || (win.confidence == Confidence::Low && win.usable_for_measurement)
            {
                safety_violations += 1;
            }
        }
        for st in &tr.stairs {
            if st.source != "scan"
                || !st.requires_user_confirmation
                || (st.confidence == Confidence::Low && st.usable_for_measurement)
            {
                safety_violations += 1;
            }
        }
        for rm in &tr.rooms {
            if rm.source != "scan"
                || !rm.requires_user_confirmation
                || (rm.confidence == Confidence::Low && rm.usable_for_measurement)
            {
                safety_violations += 1;
            }
        }

        // 3. Match Walls
        let mut matched_det_walls = vec![false; tr.walls.len()];
        for gw in &gt.walls {
            let mut best = None;
            for (di, dw) in tr.walls.iter().enumerate() {
                if matched_det_walls[di] {
                    continue;
                }
                let d = seg_match_distance(gw.start_px, gw.end_px, dw.start_px, dw.end_px);
                if d <= 22.0 && best.is_none_or(|(_, bd)| d < bd) {
                    best = Some((di, d));
                }
            }
            if let Some((di, _)) = best {
                matched_det_walls[di] = true;
                wall_counts.true_positives += 1;
                wall_thick_errs.push((tr.walls[di].thickness_px - gw.thickness_px).abs());
            } else {
                wall_counts.false_negatives += 1;
            }
        }
        wall_counts.false_positives += matched_det_walls.iter().filter(|&&m| !m).count();

        // 4. Match Doors
        let mut matched_det_doors = vec![false; tr.doors.len()];
        for gd in &gt.doors {
            let gmid = gd.hinge_px.midpoint(gd.latch_px);
            let mut best = None;
            for (di, dd) in tr.doors.iter().enumerate() {
                if matched_det_doors[di] {
                    continue;
                }
                let dmid = dd.hinge_px.midpoint(dd.latch_px);
                let dist = gmid.dist(dmid);
                if dist <= 24.0 && best.is_none_or(|(_, bd)| dist < bd) {
                    best = Some((di, dist));
                }
            }
            if let Some((di, _)) = best {
                matched_det_doors[di] = true;
                door_counts.true_positives += 1;
                door_width_errs.push((tr.doors[di].width_px - gd.width_px).abs());
            } else {
                door_counts.false_negatives += 1;
            }
        }
        door_counts.false_positives += matched_det_doors.iter().filter(|&&m| !m).count();

        // 5. Match Windows
        let mut matched_det_wins = vec![false; tr.windows.len()];
        for gwin in &gt.windows {
            let gmid = gwin.start_px.midpoint(gwin.end_px);
            let mut best = None;
            for (wi, dwin) in tr.windows.iter().enumerate() {
                if matched_det_wins[wi] {
                    continue;
                }
                let dmid = dwin.start_px.midpoint(dwin.end_px);
                let dist = gmid.dist(dmid);
                if dist <= 24.0 && best.is_none_or(|(_, bd)| dist < bd) {
                    best = Some((wi, dist));
                }
            }
            if let Some((wi, _)) = best {
                matched_det_wins[wi] = true;
                win_counts.true_positives += 1;
            } else {
                win_counts.false_negatives += 1;
            }
        }
        win_counts.false_positives += matched_det_wins.iter().filter(|&&m| !m).count();

        // 6. Match Stairs
        let mut matched_det_stairs = vec![false; tr.stairs.len()];
        for gst in &gt.stairs {
            let gmid = gst.start_px.midpoint(gst.end_px);
            let mut best = None;
            for (si, dst) in tr.stairs.iter().enumerate() {
                if matched_det_stairs[si] {
                    continue;
                }
                let dmid = dst.start_px.midpoint(dst.end_px);
                let dist = gmid.dist(dmid);
                if dist <= 30.0 && best.is_none_or(|(_, bd)| dist < bd) {
                    best = Some((si, dist));
                }
            }
            if let Some((si, _)) = best {
                matched_det_stairs[si] = true;
                stair_counts.true_positives += 1;
            } else {
                stair_counts.false_negatives += 1;
            }
        }
        stair_counts.false_positives += matched_det_stairs.iter().filter(|&&m| !m).count();

        // 7. Match Rooms
        let mut matched_det_rooms = vec![false; tr.rooms.len()];
        for grm in &gt.rooms {
            let mut best = None;
            for (ri, drm) in tr.rooms.iter().enumerate() {
                if matched_det_rooms[ri] {
                    continue;
                }
                if point_in_polygon(grm.center_px, &drm.polygon_px) {
                    let area_err =
                        (drm.area_m2.value - grm.clear_area_m2).abs() / grm.clear_area_m2.max(0.1);
                    best = Some((ri, area_err));
                    break;
                }
            }
            if let Some((ri, area_err)) = best {
                matched_det_rooms[ri] = true;
                room_counts.true_positives += 1;
                room_area_rel_errs.push(area_err);
            } else {
                room_counts.false_negatives += 1;
            }
        }
        room_counts.false_positives += matched_det_rooms.iter().filter(|&&m| !m).count();

        let _ = FRAC_PI_2;
    }

    let mean = |v: &[f64]| -> f64 {
        if v.is_empty() {
            0.0
        } else {
            v.iter().sum::<f64>() / (v.len() as f64)
        }
    };

    BenchmarkSummary {
        plan_count: n_plans,
        mean_deskew_error_deg: mean(&deskew_errors),
        max_deskew_error_deg: deskew_errors.iter().copied().fold(0.0f64, f64::max),
        walls: wall_counts.into(),
        doors: door_counts.into(),
        windows: win_counts.into(),
        stairs: stair_counts.into(),
        rooms: room_counts.into(),
        mean_wall_thickness_mae_px: mean(&wall_thick_errs),
        mean_door_width_mae_px: mean(&door_width_errs),
        mean_room_area_rel_error: mean(&room_area_rel_errs),
        safety_rule_violations: safety_violations,
    }
}
