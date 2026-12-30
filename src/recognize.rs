// Copyright 2026 Nimer Contributors
// SPDX-License-Identifier: Apache-2.0

//! Clean-room geometric & calibrated feature-scoring recognizer for architectural
//! floor plan scans:
//! - Parallel opposite stroke pairing + EDT thick-wall extraction (solid, double-line, hatched)
//! - L / T / X corner healing and opening-bridged host wall consolidation
//! - Door recognition (wall gap + quarter-circle swing arc + leaf line -> hinge, swing, width)
//! - Window recognition (triple/quadruple thin parallel glazing lines + raster profile verification)
//! - Stair recognition (>= 4 equidistant parallel treads bounded by stringers + direction arrow)
//! - Closed Room region extraction via connected components on the wall-sealed mask
//! - Calibrated confidence scoring & safety enforcement (`requires_user_confirmation: true`,
//!   `Confidence::Low` => `usable_for_measurement: false`)

use crate::preprocess::{BinaryMask, PreprocessOutput};
use crate::types::{
    BBox2, BuildingModel, BuildingOpening, BuildingSpace, BuildingStair, BuildingWall,
    BuildingWallJoin, CanonicalDocument, ClassifierCalibration, Confidence, Curve2, DraftingRecord,
    ENGINE_VERSION, FileReport, JoinEnd, JoinKind, LayerRecord, LocalizedText, Point2, Reason, Ref,
    ReportCounts, ReportItem, ScanTraceBundle, ScanTraceResult, SpaceBoundaryEdge, StairFlight,
    StoreyRecord, SwingDirection, SwingRecord, TracedDoor, TracedRoom, TracedStair, TracedWall,
    TracedWindow, UnclassifiedPrimitive, Val, WallFillStyle, WallJoin,
};
use crate::vectorize::{VectorArc, VectorSegment, VectorizeOutput, douglas_peucker};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::f64::consts::{FRAC_PI_2, PI};

/// Configurable geometric thresholds and Apache-2.0 feature-scoring classifier parameters
/// calibrated solely on synthetic architectural plans.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecognitionConfig {
    pub calibration: ClassifierCalibration,
    /// Minimum thickness in pixels for a single skeleton ridge to qualify as a solid-filled wall.
    pub min_solid_wall_thickness_px: f64,
    /// Minimum and maximum centerline separation for double-line hollow / hatched walls.
    pub min_double_wall_thickness_px: f64,
    pub max_wall_thickness_px: f64,
    /// Minimum wall segment length in pixels.
    pub min_wall_length_px: f64,
    /// Minimum and maximum door width (and swing radius) in pixels.
    pub min_door_width_px: f64,
    pub max_door_width_px: f64,
    /// Minimum and maximum window width in pixels.
    pub min_window_width_px: f64,
    pub max_window_width_px: f64,
    /// Minimum number of parallel equidistant stair treads (`>= 4`).
    pub min_stair_treads: usize,
    pub min_stair_width_px: f64,
    pub max_stair_width_px: f64,
    pub min_stair_tread_depth_px: f64,
    pub max_stair_tread_depth_px: f64,
    /// Minimum interior closed room area in square pixels.
    pub min_room_area_px2: f64,
}

impl Default for RecognitionConfig {
    fn default() -> Self {
        Self {
            calibration: ClassifierCalibration::default(),
            min_solid_wall_thickness_px: 5.2,
            min_double_wall_thickness_px: 5.5,
            max_wall_thickness_px: 46.0,
            min_wall_length_px: 14.0,
            min_door_width_px: 15.0,
            max_door_width_px: 200.0,
            min_window_width_px: 16.0,
            max_window_width_px: 280.0,
            min_stair_treads: 4,
            min_stair_width_px: 20.0,
            max_stair_width_px: 220.0,
            min_stair_tread_depth_px: 5.5,
            max_stair_tread_depth_px: 42.0,
            min_room_area_px2: 1200.0,
        }
    }
}

impl RecognitionConfig {
    /// Returns a `RecognitionConfig` whose pixel and area tolerances are scaled relative to
    /// the `50 px/m` reference baseline.
    pub fn for_scale(scale: f64) -> Self {
        let s = scale.clamp(0.25, 8.0);
        let d = Self::default();
        Self {
            calibration: d.calibration,
            min_solid_wall_thickness_px: (d.min_solid_wall_thickness_px * s).max(2.2),
            min_double_wall_thickness_px: (d.min_double_wall_thickness_px * s).max(2.5),
            max_wall_thickness_px: (d.max_wall_thickness_px * s).max(10.0),
            min_wall_length_px: (d.min_wall_length_px * s).max(5.0),
            min_door_width_px: (d.min_door_width_px * s).max(6.0),
            max_door_width_px: d.max_door_width_px * s,
            min_window_width_px: (d.min_window_width_px * s).max(6.0),
            max_window_width_px: d.max_window_width_px * s,
            min_stair_treads: d.min_stair_treads,
            min_stair_width_px: (d.min_stair_width_px * s).max(8.0),
            max_stair_width_px: d.max_stair_width_px * s,
            min_stair_tread_depth_px: (d.min_stair_tread_depth_px * s).max(2.5),
            max_stair_tread_depth_px: d.max_stair_tread_depth_px * s,
            min_room_area_px2: (d.min_room_area_px2 * s * s).max(150.0),
        }
    }
}

// ============================================================================
// Geometric Helpers
// ============================================================================

/// Undirected angle difference in `[0, pi/2]`.
#[inline]
fn undirected_angle_diff(a1: f64, a2: f64) -> f64 {
    let mut d = (a1 - a2).abs() % PI;
    if d > FRAC_PI_2 {
        d = PI - d;
    }
    d
}

/// Canonical unit direction vector with `x > 0` (or `x == 0 && y >= 0`).
#[inline]
fn canonical_axis(a: Point2, b: Point2) -> Point2 {
    let dx = b.x - a.x;
    let dy = b.y - a.y;
    let len = (dx * dx + dy * dy).sqrt();
    if len < 1e-9 {
        return Point2::new(1.0, 0.0);
    }
    let ux = dx / len;
    let uy = dy / len;
    if ux > 1e-6 || (ux.abs() <= 1e-6 && uy >= 0.0) {
        Point2::new(ux, uy)
    } else {
        Point2::new(-ux, -uy)
    }
}

#[inline]
fn dot(a: Point2, b: Point2) -> f64 {
    a.x * b.x + a.y * b.y
}

#[inline]
fn cross(a: Point2, b: Point2) -> f64 {
    a.x * b.y - a.y * b.x
}

#[inline]
fn sub(a: Point2, b: Point2) -> Point2 {
    Point2::new(a.x - b.x, a.y - b.y)
}

#[inline]
fn add(a: Point2, b: Point2) -> Point2 {
    Point2::new(a.x + b.x, a.y + b.y)
}

#[inline]
fn scale(a: Point2, s: f64) -> Point2 {
    Point2::new(a.x * s, a.y * s)
}

#[inline]
fn point_to_segment_dist(p: Point2, a: Point2, b: Point2) -> (f64, f64, Point2) {
    let ab = sub(b, a);
    let len2 = dot(ab, ab);
    if len2 < 1e-12 {
        return (p.dist(a), 0.0, a);
    }
    let t = (dot(sub(p, a), ab) / len2).clamp(0.0, 1.0);
    let proj = add(a, scale(ab, t));
    (p.dist(proj), t * len2.sqrt(), proj)
}

/// Intersection of infinite lines `(a1 -> a2)` and `(b1 -> b2)`.
/// Returns `(intersection_point, s_along_a_px, s_along_b_px)` where `s` is signed distance from `a1` / `b1`.
fn intersect_lines(a1: Point2, a2: Point2, b1: Point2, b2: Point2) -> Option<(Point2, f64, f64)> {
    let la = a1.dist(a2);
    let lb = b1.dist(b2);
    if la < 1e-9 || lb < 1e-9 {
        return None;
    }
    let ua = scale(sub(a2, a1), 1.0 / la);
    let ub = scale(sub(b2, b1), 1.0 / lb);
    let denom = cross(ua, ub);
    if denom.abs() < 1e-6 {
        return None;
    }
    let d = sub(b1, a1);
    let sa = cross(d, ub) / denom;
    let sb = cross(d, ua) / denom;
    let pt = add(a1, scale(ua, sa));
    Some((pt, sa, sb))
}

// ============================================================================
// 1. Collinear Segment Consolidation (repairs T/X junction splits)
// ============================================================================

fn consolidate_collinear_segments(
    raw: &[VectorSegment],
    solid_thresh: f64,
    max_gap_px: f64,
    tol_scale: f64,
) -> Vec<VectorSegment> {
    let mut segs = raw.to_vec();
    loop {
        let mut merged_any = false;
        let n = segs.len();
        let mut used = vec![false; n];
        let mut next = Vec::with_capacity(n);

        for i in 0..n {
            if used[i] {
                continue;
            }
            let mut cur = segs[i].clone();
            let cur_is_solid = cur.thickness_px >= solid_thresh;

            loop {
                let mut changed = false;
                let axis = canonical_axis(cur.start, cur.end);
                let normal = Point2::new(-axis.y, axis.x);
                let s0 = dot(cur.start, axis);
                let s1 = dot(cur.end, axis);
                let (c_min, c_max) = if s0 <= s1 { (s0, s1) } else { (s1, s0) };
                let c_lat = 0.5 * (dot(cur.start, normal) + dot(cur.end, normal));

                for j in (i + 1)..n {
                    if used[j] {
                        continue;
                    }
                    let cand = &segs[j];
                    let cand_is_solid = cand.thickness_px >= solid_thresh;
                    if cur_is_solid != cand_is_solid {
                        continue;
                    }
                    if cur_is_solid
                        && (cur.thickness_px - cand.thickness_px).abs() > 4.5 * tol_scale
                    {
                        continue;
                    }
                    if undirected_angle_diff(cur.angle_rad(), cand.angle_rad())
                        > 1.5f64.to_radians()
                    {
                        continue;
                    }

                    let lat_a = (dot(cand.start, normal) - c_lat).abs();
                    let lat_b = (dot(cand.end, normal) - c_lat).abs();
                    let lat_tol = if cur_is_solid { 3.5 } else { 2.4 } * tol_scale;
                    if lat_a > lat_tol || lat_b > lat_tol {
                        continue;
                    }

                    let b0 = dot(cand.start, axis);
                    let b1 = dot(cand.end, axis);
                    let (b_min, b_max) = if b0 <= b1 { (b0, b1) } else { (b1, b0) };

                    let gap = if b_min > c_max {
                        b_min - c_max
                    } else if c_min > b_max {
                        c_min - b_max
                    } else {
                        0.0
                    };

                    if gap <= max_gap_px {
                        let new_min = c_min.min(b_min);
                        let new_max = c_max.max(b_max);
                        let w1 = cur.length();
                        let w2 = cand.length();
                        let w_sum = (w1 + w2).max(1e-6);
                        let cand_lat = 0.5 * (dot(cand.start, normal) + dot(cand.end, normal));
                        let merged_lat = (c_lat * w1 + cand_lat * w2) / w_sum;

                        cur.start = add(scale(axis, new_min), scale(normal, merged_lat));
                        cur.end = add(scale(axis, new_max), scale(normal, merged_lat));
                        cur.thickness_px = (cur.thickness_px * w1 + cand.thickness_px * w2) / w_sum;
                        cur.max_thickness_px = cur.max_thickness_px.max(cand.max_thickness_px);
                        used[j] = true;
                        changed = true;
                        merged_any = true;
                        break;
                    }
                }
                if !changed {
                    break;
                }
            }
            used[i] = true;
            next.push(cur);
        }

        segs = next;
        if !merged_any {
            break;
        }
    }

    for (idx, s) in segs.iter_mut().enumerate() {
        s.id = idx;
    }
    segs
}

// ============================================================================
// 2. Stair Recognition (>= 4 parallel equidistant treads + stringers + arrow)
// ============================================================================

struct DetectedStairInternal {
    stair: TracedStair,
    claimed_segments: BTreeSet<usize>,
}

fn detect_stairs(
    segs: &[VectorSegment],
    mask: &BinaryMask,
    px_per_meter: f64,
    scale_provided: bool,
    config: &RecognitionConfig,
) -> Vec<DetectedStairInternal> {
    let thin_indices: Vec<usize> = segs
        .iter()
        .enumerate()
        .filter(|(_, s)| {
            s.thickness_px < config.min_solid_wall_thickness_px
                && s.length() >= config.min_stair_width_px
                && s.length() <= config.max_stair_width_px
        })
        .map(|(i, _)| i)
        .collect();

    let mut used_treads: BTreeSet<usize> = BTreeSet::new();
    let mut results: Vec<DetectedStairInternal> = Vec::new();

    for &seed_idx in &thin_indices {
        if used_treads.contains(&seed_idx) {
            continue;
        }
        let seed = &segs[seed_idx];
        let tread_axis = canonical_axis(seed.start, seed.end);
        let flight_axis = Point2::new(-tread_axis.y, tread_axis.x);

        let seed_t0 = dot(seed.start, tread_axis);
        let seed_t1 = dot(seed.end, tread_axis);
        let (seed_min_t, seed_max_t) = if seed_t0 <= seed_t1 {
            (seed_t0, seed_t1)
        } else {
            (seed_t1, seed_t0)
        };
        let seed_len = seed_max_t - seed_min_t;

        // Collect all parallel segments overlapping laterally with `seed` by >= 72% and matching width.
        let mut aligned: Vec<(usize, f64, f64, f64)> = Vec::new();
        for &cand_idx in &thin_indices {
            if used_treads.contains(&cand_idx) {
                continue;
            }
            let cand = &segs[cand_idx];
            if undirected_angle_diff(seed.angle_rad(), cand.angle_rad()) > 5.0f64.to_radians() {
                continue;
            }
            let t0 = dot(cand.start, tread_axis);
            let t1 = dot(cand.end, tread_axis);
            let (c_min_t, c_max_t) = if t0 <= t1 { (t0, t1) } else { (t1, t0) };
            let c_len = c_max_t - c_min_t;

            if (c_len - seed_len).abs() > 0.25 * seed_len.max(1.0) {
                continue;
            }
            let ov = (seed_max_t.min(c_max_t) - seed_min_t.max(c_min_t)).max(0.0);
            if ov < 0.72 * seed_len.max(c_len) {
                continue;
            }

            let s_pos = 0.5 * (dot(cand.start, flight_axis) + dot(cand.end, flight_axis));
            aligned.push((cand_idx, s_pos, c_min_t, c_max_t));
        }

        if aligned.len() < config.min_stair_treads {
            continue;
        }
        aligned.sort_by(|a, b| a.1.total_cmp(&b.1));

        // Deduplicate near-identical overlapping tread lines (`ds < 2.5px`).
        let mut dedup: Vec<(usize, f64, f64, f64)> = Vec::with_capacity(aligned.len());
        for item in aligned {
            if let Some(last) = dedup.last()
                && (item.1 - last.1).abs() < 2.5
            {
                continue;
            }
            dedup.push(item);
        }

        if dedup.len() < config.min_stair_treads {
            continue;
        }

        // Find longest contiguous equidistant ladder run.
        let mut best_run: Option<(usize, usize)> = None;
        for start in 0..dedup.len() {
            if start + config.min_stair_treads > dedup.len() {
                break;
            }
            let first_step = dedup[start + 1].1 - dedup[start].1;
            if first_step < config.min_stair_tread_depth_px
                || first_step > config.max_stair_tread_depth_px
            {
                continue;
            }
            let mut end = start + 1;
            let mut running_mean = first_step;
            while end + 1 < dedup.len() {
                let step = dedup[end + 1].1 - dedup[end].1;
                if step >= config.min_stair_tread_depth_px
                    && step <= config.max_stair_tread_depth_px
                    && (step - running_mean).abs() <= 0.36 * running_mean
                {
                    let count = (end - start + 1) as f64;
                    running_mean = (running_mean * count + step) / (count + 1.0);
                    end += 1;
                } else {
                    break;
                }
            }
            let run_len = end - start + 1;
            if run_len >= config.min_stair_treads
                && best_run.is_none_or(|(bs, be)| run_len > (be - bs + 1))
            {
                best_run = Some((start, end));
            }
        }

        let Some((r_start, r_end)) = best_run else {
            continue;
        };
        let run = &dedup[r_start..=r_end];
        let tread_line_count = run.len();

        let spacings: Vec<f64> = run.windows(2).map(|w| w[1].1 - w[0].1).collect();
        let mean_spacing = spacings.iter().sum::<f64>() / (spacings.len() as f64);
        let var_spacing = spacings
            .iter()
            .map(|d| (d - mean_spacing).powi(2))
            .sum::<f64>()
            / (spacings.len() as f64);
        let cv_spacing = var_spacing.sqrt() / mean_spacing.max(1e-6);
        if cv_spacing > 0.28 {
            continue;
        }

        let s_min = run[0].1;
        let s_max = run[run.len() - 1].1;
        let flight_len = (s_max - s_min).max(1.0);
        let t_left = run.iter().map(|r| r.2).sum::<f64>() / (run.len() as f64);
        let t_right = run.iter().map(|r| r.3).sum::<f64>() / (run.len() as f64);
        let stair_width_px = (t_right - t_left).abs();

        // Verify stringer lines (or continuous stringer ink) along `t_left` and `t_right`.
        let mut left_stringer_cov = 0.0f64;
        let mut right_stringer_cov = 0.0f64;
        let mut stringer_seg_ids = Vec::new();

        for (idx, seg) in segs.iter().enumerate() {
            let seg_angle_diff =
                undirected_angle_diff(seg.angle_rad(), flight_axis.y.atan2(flight_axis.x));
            if seg_angle_diff > 7.0f64.to_radians() {
                continue;
            }
            let t_mid = 0.5 * (dot(seg.start, tread_axis) + dot(seg.end, tread_axis));
            let s0 = dot(seg.start, flight_axis);
            let s1 = dot(seg.end, flight_axis);
            let (sg_min, sg_max) = if s0 <= s1 { (s0, s1) } else { (s1, s0) };
            let ov = (s_max.min(sg_max) - s_min.max(sg_min)).max(0.0);
            if ov < 0.35 * flight_len {
                continue;
            }

            let tol = 5.5 + 0.5 * seg.thickness_px;
            if (t_mid - t_left).abs() <= tol {
                left_stringer_cov += ov / flight_len;
                if seg.thickness_px < config.min_solid_wall_thickness_px
                    && seg.length() <= 1.35 * flight_len
                {
                    stringer_seg_ids.push(idx);
                }
            } else if (t_mid - t_right).abs() <= tol {
                right_stringer_cov += ov / flight_len;
                if seg.thickness_px < config.min_solid_wall_thickness_px
                    && seg.length() <= 1.35 * flight_len
                {
                    stringer_seg_ids.push(idx);
                }
            }
        }

        // Fallback pixel-level stringer ink verification in case stringer was merged into surrounding room contour.
        let sample_stringer_ink = |t_edge: f64| -> f64 {
            let steps = 20usize;
            let mut hits = 0usize;
            for k in 0..=steps {
                let s = s_min + (flight_len * (k as f64)) / (steps as f64);
                let p = add(scale(tread_axis, t_edge), scale(flight_axis, s));
                let mut found = false;
                for dy in -2..=2 {
                    for dx in -2..=2 {
                        if mask.get(p.x.round() as i32 + dx, p.y.round() as i32 + dy) != 0 {
                            found = true;
                            break;
                        }
                    }
                    if found {
                        break;
                    }
                }
                if found {
                    hits += 1;
                }
            }
            (hits as f64) / ((steps + 1) as f64)
        };

        let left_support = left_stringer_cov.min(1.0).max(sample_stringer_ink(t_left));
        let right_support = right_stringer_cov
            .min(1.0)
            .max(sample_stringer_ink(t_right));

        if left_support < 0.60 || right_support < 0.60 {
            continue;
        }

        let mut claimed: BTreeSet<usize> = run.iter().map(|r| r.0).collect();
        for &sid in &stringer_seg_ids {
            claimed.insert(sid);
        }

        // Check for central walking-line shaft and arrowhead chevrons.
        let t_center = 0.5 * (t_left + t_right);
        let mut has_shaft = false;
        let mut arrow_at_max_votes = 0.0f64;
        let mut arrow_at_min_votes = 0.0f64;

        for (idx, seg) in segs.iter().enumerate() {
            if claimed.contains(&idx) || seg.thickness_px >= config.min_solid_wall_thickness_px {
                continue;
            }
            let mid = seg.midpoint();
            let t_m = dot(mid, tread_axis);
            let s_m = dot(mid, flight_axis);

            if (t_m - t_center).abs() > 0.36 * stair_width_px
                || s_m < s_min - 18.0
                || s_m > s_max + 18.0
            {
                continue;
            }

            let ang_to_flight =
                undirected_angle_diff(seg.angle_rad(), flight_axis.y.atan2(flight_axis.x));
            if ang_to_flight <= 7.0f64.to_radians() && seg.length() >= 0.40 * flight_len {
                has_shaft = true;
                claimed.insert(idx);
            } else if (14.0f64.to_radians()..=72.0f64.to_radians()).contains(&ang_to_flight)
                && seg.length() >= 3.0
                && seg.length() <= 0.65 * stair_width_px
            {
                // Diagonal arrowhead chevron candidate near `s_max` or `s_min`.
                if (s_m - s_max).abs() <= mean_spacing * 1.6 {
                    arrow_at_max_votes += 1.0;
                    claimed.insert(idx);
                } else if (s_m - s_min).abs() <= mean_spacing * 1.6 {
                    arrow_at_min_votes += 1.0;
                    claimed.insert(idx);
                }
            }
        }

        // Also check diagonal foreground pixel density near `(t_center, s_max)` vs `(t_center, s_min)`
        // in case short arrowhead barbs were pruned or merged during thinning.
        if has_shaft && arrow_at_max_votes == 0.0 && arrow_at_min_votes == 0.0 {
            let probe_chevron = |s_tip: f64, dir_sign: f64| -> usize {
                let mut count = 0usize;
                for back in 2..=(mean_spacing.round() as i32).clamp(4, 14) {
                    let s = s_tip - dir_sign * (back as f64);
                    for side in [-1.0, 1.0] {
                        let t = t_center + side * (back as f64) * 0.75;
                        let p = add(scale(tread_axis, t), scale(flight_axis, s));
                        if mask.get(p.x.round() as i32, p.y.round() as i32) != 0 {
                            count += 1;
                        }
                    }
                }
                count
            };
            let c_max = probe_chevron(s_max, 1.0);
            let c_min = probe_chevron(s_min, -1.0);
            if c_max >= 4 && c_max >= c_min + 3 {
                arrow_at_max_votes += 1.5;
            } else if c_min >= 4 && c_min >= c_max + 3 {
                arrow_at_min_votes += 1.5;
            }
        }

        let (has_direction_arrow, direction_angle_rad) =
            if arrow_at_max_votes > arrow_at_min_votes && arrow_at_max_votes >= 1.0 {
                (true, Some(flight_axis.y.atan2(flight_axis.x)))
            } else if arrow_at_min_votes > arrow_at_max_votes && arrow_at_min_votes >= 1.0 {
                (true, Some((-flight_axis.y).atan2(-flight_axis.x)))
            } else {
                (false, None)
            };

        for &tid in &claimed {
            used_treads.insert(tid);
        }

        let start_px = add(scale(tread_axis, t_center), scale(flight_axis, s_min));
        let end_px = add(scale(tread_axis, t_center), scale(flight_axis, s_max));
        let corners = [
            add(scale(tread_axis, t_left), scale(flight_axis, s_min)),
            add(scale(tread_axis, t_right), scale(flight_axis, s_min)),
            add(scale(tread_axis, t_right), scale(flight_axis, s_max)),
            add(scale(tread_axis, t_left), scale(flight_axis, s_max)),
        ];
        let bbox_px = BBox2::from_points(&corners).unwrap_or(BBox2 {
            min: start_px,
            max: end_px,
        });

        // Claim any remaining short interior fragments inside the stair's oriented envelope
        // (including arrowhead-split terminal treads within +/- 1.6 * mean_spacing) so they
        // are never mispaired as a short double-line wall or window.
        for (idx, seg) in segs.iter().enumerate() {
            if seg.length() <= 1.35 * flight_len.max(stair_width_px) {
                let mid = seg.midpoint();
                let tm = dot(mid, tread_axis);
                let sm = dot(mid, flight_axis);
                if tm >= t_left.min(t_right) - 6.0
                    && tm <= t_left.max(t_right) + 6.0
                    && sm >= s_min - 1.65 * mean_spacing
                    && sm <= s_max + 1.65 * mean_spacing
                {
                    claimed.insert(idx);
                    used_treads.insert(idx);
                }
            }
        }

        // Feature-scoring classifier for stairs.
        let count_score = ((tread_line_count as f64 - 3.0) / 5.0).clamp(0.4, 1.0);
        let reg_score = (1.0 - cv_spacing / 0.30).clamp(0.0, 1.0);
        let str_score = (0.5 * (left_support + right_support)).clamp(0.0, 1.0);
        let arrow_bonus = if has_direction_arrow { 0.08 } else { 0.0 };
        let raw_score = (0.35 * count_score + 0.35 * reg_score + 0.25 * str_score + arrow_bonus)
            .clamp(0.0, 1.0);

        let reasons = vec![
            Reason::new(
                "equidistant_treads",
                reg_score,
                format!(
                    "{tread_line_count} parallel treads, spacing={mean_spacing:.1}px (CV={cv_spacing:.2})"
                ),
            ),
            Reason::new(
                "stringer_bounds",
                str_score,
                format!("bounding stringer support=({left_support:.2}, {right_support:.2})"),
            ),
            Reason::new(
                "direction_arrow",
                if has_direction_arrow { 1.0 } else { 0.0 },
                if has_direction_arrow {
                    "walking-line direction arrow detected"
                } else {
                    "no walking-line direction arrow detected"
                },
            ),
        ];

        let basis = vec![Ref::scan_outline(
            "scan",
            corners.iter().map(|p| [p.x, p.y]).collect(),
        )];

        let step_tread_count = tread_line_count;
        let riser_count = tread_line_count + 1;

        let width_m = Val::from_scan(
            stair_width_px / px_per_meter,
            raw_score,
            config.calibration,
            scale_provided,
            basis.clone(),
            reasons.clone(),
        );
        let tread_m = Val::from_scan(
            mean_spacing / px_per_meter,
            raw_score,
            config.calibration,
            scale_provided,
            basis,
            reasons.clone(),
        );
        let confidence = config.calibration.classify(raw_score);
        let usable = scale_provided && confidence != Confidence::Low;

        let id = format!("stair-{}", results.len() + 1);
        let label = format!("ST{}", results.len() + 1);

        results.push(DetectedStairInternal {
            stair: TracedStair {
                id,
                label,
                start_px,
                end_px,
                bbox_px,
                width_px: stair_width_px,
                width_m,
                tread_px: mean_spacing,
                tread_m,
                tread_count: step_tread_count,
                riser_count,
                has_direction_arrow,
                direction_angle_rad,
                source: "scan".to_string(),
                confidence,
                confidence_score: raw_score,
                requires_user_confirmation: true,
                usable_for_measurement: usable,
                reasons,
                confirmed: None,
            },
            claimed_segments: claimed,
        });
    }

    results
}

// ============================================================================
// 3. Parallel Cross-Section Profile Helper & Window Pre-Cluster Detection
// ============================================================================

/// Counts distinct foreground line runs along a perpendicular profile of half-width `half_span`
/// centered at `center` normal to `axis`.
fn count_perpendicular_foreground_runs(
    mask: &BinaryMask,
    center: Point2,
    axis: Point2,
    half_span: f64,
) -> usize {
    let normal = Point2::new(-axis.y, axis.x);
    let step = 0.5f64;
    let n = (half_span / step).ceil() as isize;
    let mut in_run = false;
    let mut run_pixels = 0usize;
    let mut runs = 0usize;

    for k in -n..=n {
        let d = (k as f64) * step;
        let p = add(center, scale(normal, d));
        let fg = mask.get(p.x.round() as i32, p.y.round() as i32) != 0;
        if fg {
            if !in_run {
                in_run = true;
                run_pixels = 1;
            } else {
                run_pixels += 1;
            }
        } else if in_run {
            // Only count thin glazing/frame strokes (width <= 6.5px => <= 13 half-px steps).
            if run_pixels <= 14 {
                runs += 1;
            } else {
                // Solid thick wall fill encountered! Return 1 so solid walls are never called windows.
                return 1;
            }
            in_run = false;
            run_pixels = 0;
        }
    }
    if in_run {
        if run_pixels <= 14 {
            runs += 1;
        } else {
            return 1;
        }
    }
    runs
}

/// Samples median number of thin parallel dark line runs across the middle 70% of segment `a -> b`.
fn median_glazing_runs_across_span(
    mask: &BinaryMask,
    a: Point2,
    b: Point2,
    half_span: f64,
) -> usize {
    let axis = canonical_axis(a, b);
    let samples = 11usize;
    let mut counts = Vec::with_capacity(samples);
    for i in 0..samples {
        let t = 0.15 + 0.70 * ((i as f64) / ((samples - 1) as f64));
        let p = a.lerp(b, t);
        counts.push(count_perpendicular_foreground_runs(
            mask, p, axis, half_span,
        ));
    }
    counts.sort_unstable();
    counts[counts.len() / 2]
}

// ============================================================================
// 4. Wall Span Extraction (Solid-Filled EDT Ridges & Parallel Wall Pairing)
// ============================================================================

#[derive(Debug, Clone)]
struct WallSpan {
    start: Point2,
    end: Point2,
    thickness_px: f64,
    fill_style: WallFillStyle,
    raw_score: f64,
    reasons: Vec<Reason>,
    hosted_doors: Vec<usize>,
    hosted_windows: Vec<usize>,
}

impl WallSpan {
    fn length(&self) -> f64 {
        self.start.dist(self.end)
    }

    fn angle_rad(&self) -> f64 {
        (self.end.y - self.start.y).atan2(self.end.x - self.start.x)
    }
}

fn extract_initial_wall_spans(
    segs: &[VectorSegment],
    mask: &BinaryMask,
    claimed: &mut BTreeSet<usize>,
    config: &RecognitionConfig,
) -> Vec<WallSpan> {
    let mut walls = Vec::new();

    // 4a. Solid-filled thick walls via EDT ridge thickness.
    for (idx, seg) in segs.iter().enumerate() {
        if claimed.contains(&idx) {
            continue;
        }
        if seg.thickness_px >= config.min_solid_wall_thickness_px
            && seg.thickness_px <= config.max_wall_thickness_px
            && seg.length() >= config.min_wall_length_px.max(1.75 * seg.thickness_px)
        {
            claimed.insert(idx);
            let len_score = (seg.length() / 45.0).clamp(0.55, 1.0);
            let thick_score = ((seg.thickness_px - 4.0) / 8.0).clamp(0.60, 1.0);
            let raw_score = (0.55 * len_score + 0.45 * thick_score).clamp(0.0, 1.0);
            walls.push(WallSpan {
                start: seg.start,
                end: seg.end,
                thickness_px: seg.thickness_px,
                fill_style: WallFillStyle::SolidFilled,
                raw_score,
                reasons: vec![Reason::new(
                    "solid_ridge_thickness",
                    raw_score,
                    format!(
                        "solid-filled wall ridge thickness={:.1}px, length={:.1}px",
                        seg.thickness_px,
                        seg.length()
                    ),
                )],
                hosted_doors: Vec::new(),
                hosted_windows: Vec::new(),
            });
        }
    }

    // 4b. Parallel opposite stroke pairing for double-line hollow and hatched walls.
    // Track paired 1D intervals per segment along its axis so a long uninterrupted outer wall
    // face can pair cleanly with multiple split opposite inner wall segments!
    let mut thin_candidates: Vec<usize> = segs
        .iter()
        .enumerate()
        .filter(|(idx, s)| {
            !claimed.contains(idx)
                && s.thickness_px < config.min_solid_wall_thickness_px
                && s.length() >= config.min_wall_length_px
        })
        .map(|(idx, _)| idx)
        .collect();
    thin_candidates.sort_by(|&a, &b| segs[b].length().total_cmp(&segs[a].length()));

    let mut covered_intervals: Vec<Vec<(f64, f64)>> = vec![Vec::new(); segs.len()];
    let interval_overlaps = |list: &[(f64, f64)], lo: f64, hi: f64| -> f64 {
        list.iter()
            .map(|&(a, b)| (hi.min(b) - lo.max(a)).max(0.0))
            .sum()
    };

    for pos_a in 0..thin_candidates.len() {
        let idx_a = thin_candidates[pos_a];
        let seg_a = &segs[idx_a];
        let axis = canonical_axis(seg_a.start, seg_a.end);
        let normal = Point2::new(-axis.y, axis.x);
        let a_s0 = dot(seg_a.start, axis);
        let a_s1 = dot(seg_a.end, axis);
        let (a_min, a_max) = if a_s0 <= a_s1 {
            (a_s0, a_s1)
        } else {
            (a_s1, a_s0)
        };
        let a_lat = 0.5 * (dot(seg_a.start, normal) + dot(seg_a.end, normal));

        // Gather all compatible opposite parallel segments sorted by closest lateral wall thickness.
        let mut partners: Vec<(usize, f64, f64, f64, f64)> = Vec::new();
        for &idx_b in &thin_candidates {
            if idx_b == idx_a {
                continue;
            }
            let seg_b = &segs[idx_b];
            if undirected_angle_diff(seg_a.angle_rad(), seg_b.angle_rad()) > 1.5f64.to_radians() {
                continue;
            }
            let b_lat = 0.5 * (dot(seg_b.start, normal) + dot(seg_b.end, normal));
            let sep = (b_lat - a_lat).abs();
            let outer_thick = sep + 0.5 * (seg_a.thickness_px + seg_b.thickness_px);
            if outer_thick < config.min_double_wall_thickness_px
                || outer_thick > config.max_wall_thickness_px
            {
                continue;
            }

            let b_s0 = dot(seg_b.start, axis);
            let b_s1 = dot(seg_b.end, axis);
            let (b_min, b_max) = if b_s0 <= b_s1 {
                (b_s0, b_s1)
            } else {
                (b_s1, b_s0)
            };

            let ov_min = a_min.max(b_min);
            let ov_max = a_max.min(b_max);
            let ov = ov_max - ov_min;
            if ov < config.min_wall_length_px {
                continue;
            }
            partners.push((idx_b, b_lat, ov_min, ov_max, outer_thick));
        }

        // Prefer closest opposite face first (avoids pairing outer face with an inner window line
        // when the true opposite wall face is present, wait: inner window lines have smaller `sep`!
        // Actually outer wall face has LARGER `ov` and has NO 3-line glazing across the whole wall;
        // sorting by `ov` descending pairs full wall faces first!).
        partners.sort_by(|x, y| (y.3 - y.2).total_cmp(&(x.3 - x.2)));

        for (idx_b, b_lat, ov_min, ov_max, outer_thick) in partners {
            let ov_len = ov_max - ov_min;
            let already_a = interval_overlaps(&covered_intervals[idx_a], ov_min, ov_max);
            let already_b = interval_overlaps(&covered_intervals[idx_b], ov_min, ov_max);
            if already_a > 0.25 * ov_len || already_b > 0.25 * ov_len {
                continue;
            }

            // Guard against pairing a pure window-glazing line with a wall face:
            // if the entire `[ov_min, ov_max]` span has >= 3 parallel glazing runs across >70% of it,
            // it's a window span rather than a wall body!
            let p_start = add(scale(axis, ov_min), scale(normal, 0.5 * (a_lat + b_lat)));
            let p_end = add(scale(axis, ov_max), scale(normal, 0.5 * (a_lat + b_lat)));
            if median_glazing_runs_across_span(mask, p_start, p_end, 0.85 * outer_thick + 4.0) >= 3
                && ov_len <= config.max_window_width_px
            {
                let q1 = p_start.lerp(p_end, 0.25);
                let q3 = p_start.lerp(p_end, 0.75);
                let r1 =
                    count_perpendicular_foreground_runs(mask, q1, axis, 0.85 * outer_thick + 4.0);
                let r3 =
                    count_perpendicular_foreground_runs(mask, q3, axis, 0.85 * outer_thick + 4.0);
                if r1 >= 3 && r3 >= 3 {
                    continue;
                }
            }

            let mid_lat = 0.5 * (a_lat + b_lat);
            let start = add(scale(axis, ov_min), scale(normal, mid_lat));
            let end = add(scale(axis, ov_max), scale(normal, mid_lat));

            covered_intervals[idx_a].push((ov_min, ov_max));
            covered_intervals[idx_b].push((ov_min, ov_max));
            claimed.insert(idx_a);
            claimed.insert(idx_b);

            // Check for diagonal hatch lines inside `[ov_min, ov_max]`.
            let mut hatch_count = 0usize;
            for (h_idx, h_seg) in segs.iter().enumerate() {
                if claimed.contains(&h_idx)
                    || h_seg.thickness_px >= config.min_solid_wall_thickness_px
                {
                    continue;
                }
                let mid = h_seg.midpoint();
                let s_m = dot(mid, axis);
                let l_m = (dot(mid, normal) - mid_lat).abs();
                if s_m >= ov_min - 2.0
                    && s_m <= ov_max + 2.0
                    && l_m <= 0.55 * outer_thick
                    && h_seg.length() <= 2.2 * outer_thick
                {
                    let ang = undirected_angle_diff(h_seg.angle_rad(), axis.y.atan2(axis.x));
                    if ang >= 18.0f64.to_radians() && ang <= 78.0f64.to_radians() {
                        hatch_count += 1;
                        claimed.insert(h_idx);
                    }
                }
            }

            let fill_style = if hatch_count >= 2 {
                WallFillStyle::Hatched
            } else {
                WallFillStyle::DoubleLine
            };

            let raw_score =
                (0.55 + 0.45 * ((end.dist(start)) / 40.0).clamp(0.45, 1.0)).clamp(0.0, 1.0);

            walls.push(WallSpan {
                start,
                end,
                thickness_px: outer_thick,
                fill_style,
                raw_score,
                reasons: vec![Reason::new(
                    "parallel_stroke_pair",
                    raw_score,
                    format!(
                        "paired opposite parallel strokes ({fill_style:?}), thickness={outer_thick:.1}px, hatch_lines={hatch_count}"
                    ),
                )],
                hosted_doors: Vec::new(),
                hosted_windows: Vec::new(),
            });
        }
    }

    walls
}

// ============================================================================
// 5. Window Recognition (Gap-Spanning & Hollow-Wall-Embedded Triple/Quad Lines)
// ============================================================================

fn detect_windows(
    segs: &[VectorSegment],
    walls: &[WallSpan],
    mask: &BinaryMask,
    claimed: &mut BTreeSet<usize>,
    px_per_meter: f64,
    scale_provided: bool,
    config: &RecognitionConfig,
) -> Vec<TracedWindow> {
    let mut windows: Vec<TracedWindow> = Vec::new();

    // Helper to avoid duplicate overlapping window detections.
    let overlaps_existing = |windows: &[TracedWindow], a: Point2, b: Point2| -> bool {
        let mid = a.midpoint(b);
        windows.iter().any(|w| {
            let (d, _, _) = point_to_segment_dist(mid, w.start_px, w.end_px);
            d < 12.0
        })
    };

    // Mode A: Look at collinear gaps between wall ends for triple/quadruple parallel glazing lines!
    for i in 0..walls.len() {
        for j in (i + 1)..walls.len() {
            let w1 = &walls[i];
            let w2 = &walls[j];
            if undirected_angle_diff(w1.angle_rad(), w2.angle_rad()) > 5.5f64.to_radians() {
                continue;
            }
            let axis = canonical_axis(w1.start, w1.end);
            let normal = Point2::new(-axis.y, axis.x);
            let w1_lat = 0.5 * (dot(w1.start, normal) + dot(w1.end, normal));
            let w2_lat = 0.5 * (dot(w2.start, normal) + dot(w2.end, normal));
            let avg_thick = 0.5 * (w1.thickness_px + w2.thickness_px);
            if (w1_lat - w2_lat).abs() > 0.55 * avg_thick + 3.5 {
                continue;
            }

            let a0 = dot(w1.start, axis);
            let a1 = dot(w1.end, axis);
            let (a_min, a_max) = if a0 <= a1 { (a0, a1) } else { (a1, a0) };
            let b0 = dot(w2.start, axis);
            let b1 = dot(w2.end, axis);
            let (b_min, b_max) = if b0 <= b1 { (b0, b1) } else { (b1, b0) };

            let (gap_min, gap_max) = if a_max < b_min {
                (a_max, b_min)
            } else if b_max < a_min {
                (b_max, a_min)
            } else {
                continue;
            };

            let gap_width = gap_max - gap_min;
            if gap_width < config.min_window_width_px || gap_width > config.max_window_width_px {
                continue;
            }

            let mid_lat = 0.5 * (w1_lat + w2_lat);
            let gap_start = add(scale(axis, gap_min), scale(normal, mid_lat));
            let gap_end = add(scale(axis, gap_max), scale(normal, mid_lat));
            if overlaps_existing(&windows, gap_start, gap_end) {
                continue;
            }

            // Count parallel thin vector segments spanning this gap AND verify raster cross-section runs.
            let mut gap_segs = Vec::new();
            let mut jamb_segs = Vec::new();
            for (s_idx, seg) in segs.iter().enumerate() {
                if claimed.contains(&s_idx)
                    || seg.thickness_px >= config.min_solid_wall_thickness_px
                {
                    continue;
                }
                let mid = seg.midpoint();
                let sm = dot(mid, axis);
                let lm = (dot(mid, normal) - mid_lat).abs();
                if lm > 0.75 * avg_thick + 3.5 || sm < gap_min - 6.0 || sm > gap_max + 6.0 {
                    continue;
                }
                let ang = undirected_angle_diff(seg.angle_rad(), axis.y.atan2(axis.x));
                if ang <= 7.0f64.to_radians() {
                    let s0 = dot(seg.start, axis);
                    let s1 = dot(seg.end, axis);
                    let ov = (gap_max.min(s0.max(s1)) - gap_min.max(s0.min(s1))).max(0.0);
                    if ov >= 0.48 * gap_width {
                        gap_segs.push(s_idx);
                    }
                } else if ang >= 75.0f64.to_radians() && seg.length() <= 1.5 * avg_thick {
                    jamb_segs.push(s_idx);
                }
            }

            let raster_runs =
                median_glazing_runs_across_span(mask, gap_start, gap_end, 0.70 * avg_thick + 2.5);
            let glazing_count = gap_segs.len().max(raster_runs);

            if !(3..=5).contains(&glazing_count) || raster_runs < 3 {
                continue;
            }

            for s_idx in gap_segs.into_iter().chain(jamb_segs) {
                claimed.insert(s_idx);
            }

            let line_score = if (3..=4).contains(&glazing_count) {
                1.0
            } else {
                0.78
            };
            let wall_align_score =
                (1.0 - (w1_lat - w2_lat).abs() / avg_thick.max(1.0)).clamp(0.5, 1.0);
            let raw_score = (0.55 * line_score + 0.45 * wall_align_score).clamp(0.0, 1.0);

            let reasons = vec![
                Reason::new(
                    "parallel_glazing_lines",
                    line_score,
                    format!(
                        "{glazing_count} thin parallel glazing lines across {gap_width:.1}px wall opening"
                    ),
                ),
                Reason::new(
                    "collinear_wall_gap",
                    wall_align_score,
                    format!("hosted between aligned walls of thickness {avg_thick:.1}px"),
                ),
            ];
            let basis = vec![Ref::scan_outline(
                "scan",
                vec![[gap_start.x, gap_start.y], [gap_end.x, gap_end.y]],
            )];
            let width_m = Val::from_scan(
                gap_width / px_per_meter,
                raw_score,
                config.calibration,
                scale_provided,
                basis,
                reasons.clone(),
            );
            let confidence = config.calibration.classify(raw_score);
            let usable = scale_provided && confidence != Confidence::Low;

            let id = format!("window-{}", windows.len() + 1);
            let label = format!("WIN{}", windows.len() + 1);
            windows.push(TracedWindow {
                id,
                label,
                host_wall_id: None,
                offset_along_wall_m: 0.0,
                start_px: gap_start,
                end_px: gap_end,
                width_px: gap_width,
                width_m,
                glazing_line_count: glazing_count,
                wall_thickness_px: avg_thick,
                source: "scan".to_string(),
                confidence,
                confidence_score: raw_score,
                requires_user_confirmation: true,
                usable_for_measurement: usable,
                reasons,
                confirmed: None,
            });
        }
    }

    // Mode B: Embedded inner glazing lines inside a continuous double-line wall!
    for w in walls {
        if w.fill_style == WallFillStyle::SolidFilled {
            continue;
        }
        let axis = canonical_axis(w.start, w.end);
        let normal = Point2::new(-axis.y, axis.x);
        let w_lat = 0.5 * (dot(w.start, normal) + dot(w.end, normal));
        let ws0 = dot(w.start, axis);
        let ws1 = dot(w.end, axis);
        let (w_min, w_max) = if ws0 <= ws1 { (ws0, ws1) } else { (ws1, ws0) };

        let mut inner_lines: Vec<(usize, f64, f64)> = Vec::new();
        for (s_idx, seg) in segs.iter().enumerate() {
            if claimed.contains(&s_idx) || seg.thickness_px >= config.min_solid_wall_thickness_px {
                continue;
            }
            if undirected_angle_diff(seg.angle_rad(), axis.y.atan2(axis.x)) > 5.0f64.to_radians() {
                continue;
            }
            let lat = 0.5 * (dot(seg.start, normal) + dot(seg.end, normal));
            if (lat - w_lat).abs() > 0.36 * w.thickness_px {
                continue;
            }
            let s0 = dot(seg.start, axis);
            let s1 = dot(seg.end, axis);
            let (s_min, s_max) = if s0 <= s1 { (s0, s1) } else { (s1, s0) };
            let len = s_max - s_min;
            if s_min >= w_min - config.max_window_width_px
                && s_max <= w_max + config.max_window_width_px
                && len >= config.min_window_width_px
                && len <= config.max_window_width_px
            {
                inner_lines.push((s_idx, s_min, s_max));
            }
        }

        let mut used_inner = BTreeSet::new();
        for idx_a in 0..inner_lines.len() {
            let (seg_id_a, mut span_min, mut span_max) = inner_lines[idx_a];
            if used_inner.contains(&seg_id_a) {
                continue;
            }
            let mut group = vec![seg_id_a];
            for &(seg_id_b, b_min, b_max) in &inner_lines[(idx_a + 1)..] {
                if used_inner.contains(&seg_id_b) {
                    continue;
                }
                let ov = (span_max.min(b_max) - span_min.max(b_min)).max(0.0);
                if ov >= 0.65 * (span_max - span_min).min(b_max - b_min) {
                    span_min = span_min.min(b_min);
                    span_max = span_max.max(b_max);
                    group.push(seg_id_b);
                }
            }

            let win_start = add(scale(axis, span_min), scale(normal, w_lat));
            let win_end = add(scale(axis, span_max), scale(normal, w_lat));
            if overlaps_existing(&windows, win_start, win_end) {
                continue;
            }

            let raster_runs = median_glazing_runs_across_span(
                mask,
                win_start,
                win_end,
                0.70 * w.thickness_px + 2.0,
            );
            if !(3..=5).contains(&raster_runs) {
                continue;
            }

            for gid in &group {
                used_inner.insert(*gid);
                claimed.insert(*gid);
            }

            let win_width = span_max - span_min;
            let raw_score = 0.88f64;
            let reasons = vec![Reason::new(
                "embedded_double_wall_glazing",
                raw_score,
                format!(
                    "{raster_runs} parallel glazing/frame lines embedded in {:.1}px double-line wall",
                    w.thickness_px
                ),
            )];
            let basis = vec![Ref::scan_outline(
                "scan",
                vec![[win_start.x, win_start.y], [win_end.x, win_end.y]],
            )];
            let width_m = Val::from_scan(
                win_width / px_per_meter,
                raw_score,
                config.calibration,
                scale_provided,
                basis,
                reasons.clone(),
            );
            let confidence = config.calibration.classify(raw_score);
            let usable = scale_provided && confidence != Confidence::Low;

            let id = format!("window-{}", windows.len() + 1);
            let label = format!("WIN{}", windows.len() + 1);
            windows.push(TracedWindow {
                id,
                label,
                host_wall_id: None,
                offset_along_wall_m: 0.0,
                start_px: win_start,
                end_px: win_end,
                width_px: win_width,
                width_m,
                glazing_line_count: raster_runs,
                wall_thickness_px: w.thickness_px,
                source: "scan".to_string(),
                confidence,
                confidence_score: raw_score,
                requires_user_confirmation: true,
                usable_for_measurement: usable,
                reasons,
                confirmed: None,
            });
        }
    }

    windows
}

// ============================================================================
// 6. Door Recognition (Quarter-Circle Swing Arc + Leaf Line + Wall Gap)
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn detect_doors(
    arcs: &[VectorArc],
    segs: &[VectorSegment],
    walls: &[WallSpan],
    claimed_segs: &mut BTreeSet<usize>,
    claimed_arcs: &mut BTreeSet<usize>,
    px_per_meter: f64,
    scale_provided: bool,
    config: &RecognitionConfig,
) -> Vec<TracedDoor> {
    let mut doors: Vec<TracedDoor> = Vec::new();

    for (arc_idx, varc) in arcs.iter().enumerate() {
        if varc.thickness_px >= config.min_solid_wall_thickness_px {
            continue;
        }
        let r = varc.arc.radius;
        if r < config.min_door_width_px || r > config.max_door_width_px {
            continue;
        }
        // Quarter-circle door swing sweep check (approx 50..125 deg).
        let sweep = varc.arc.sweep_rad;
        if !(0.85..=2.20).contains(&sweep) {
            continue;
        }

        let center = varc.arc.center;
        let arc_ends = [varc.start_pt, varc.end_pt];

        // Search for best matching straight door leaf connecting near `center` (hinge)
        // to one of the two arc endpoints (`leaf_tip`), leaving the other arc endpoint as `latch`.
        let mut best_leaf: Option<(usize, Point2, Point2, Point2, f64)> = None;
        for (s_idx, seg) in segs.iter().enumerate() {
            if claimed_segs.contains(&s_idx)
                || seg.thickness_px >= config.min_solid_wall_thickness_px
            {
                continue;
            }
            let len = seg.length();
            if len < 0.45 * r || len > 1.45 * r {
                continue;
            }

            let seg_ends = [(seg.start, seg.end), (seg.end, seg.start)];
            for &(cand_hinge, cand_tip) in &seg_ends {
                let d_center = cand_hinge.dist(center);
                if d_center > (0.38 * r).max(10.0) {
                    continue;
                }
                for (ei, &arc_tip) in arc_ends.iter().enumerate() {
                    let d_tip = cand_tip.dist(arc_tip);
                    if d_tip > (0.28 * r).max(8.5) {
                        continue;
                    }
                    let latch = arc_ends[1 - ei];
                    let score = 1.0
                        - 0.45 * (d_center / (0.40 * r).max(10.0))
                        - 0.35 * (d_tip / (0.30 * r).max(9.0))
                        - 0.20 * ((len - r).abs() / r);
                    if best_leaf.is_none_or(|(_, _, _, _, bs)| score > bs) {
                        best_leaf =
                            Some((s_idx, cand_hinge, arc_tip, latch, score.clamp(0.1, 1.0)));
                    }
                }
            }
        }

        // Determine hinge, leaf_tip, latch, and leaf_score.
        let (leaf_seg_opt, mut hinge_px, leaf_tip_px, mut latch_px, leaf_score) =
            if let Some((s_idx, h_pt, tip_pt, lat_pt, sc)) = best_leaf {
                (Some(s_idx), h_pt, tip_pt, lat_pt, sc)
            } else {
                // Fallback when leaf line was faint/broken: see if `center` and one arc endpoint
                // both lie directly on a collinear wall gap of width ~ `r`!
                let mut wall_fallback = None;
                for (ei, &cand_latch) in arc_ends.iter().enumerate() {
                    let cand_tip = arc_ends[1 - ei];
                    if (center.dist(cand_latch) - r).abs() <= 0.25 * r {
                        wall_fallback = Some((center, cand_tip, cand_latch));
                        break;
                    }
                }
                let Some((h_pt, tip_pt, lat_pt)) = wall_fallback else {
                    continue;
                };
                (None, h_pt, tip_pt, lat_pt, 0.25)
            };

        // Match against surrounding wall ends / wall gaps to snap hinge & latch cleanly onto the wall centerline.
        let mut wall_gap_score = 0.0f64;
        for i in 0..walls.len() {
            let w1 = &walls[i];
            let w1_ends = [w1.start, w1.end];
            for &e1 in &w1_ends {
                let tol = 0.75 * w1.thickness_px + 10.0;
                let d_h1 = e1.dist(hinge_px);
                let d_l1 = e1.dist(latch_px);
                if d_h1 > tol && d_l1 > tol {
                    continue;
                }
                // Look for partner collinear wall end on the opposite side of the door opening.
                for (j, w2) in walls.iter().enumerate() {
                    if j == i {
                        continue;
                    }
                    if undirected_angle_diff(w1.angle_rad(), w2.angle_rad()) > 6.5f64.to_radians() {
                        continue;
                    }
                    for &e2 in &[w2.start, w2.end] {
                        let gap = e1.dist(e2);
                        if gap < 0.55 * r || gap > 1.45 * r {
                            continue;
                        }
                        if d_h1 <= tol && e2.dist(latch_px) <= tol {
                            let sc = (1.0 - (gap - r).abs() / (0.5 * r)).clamp(0.4, 1.0);
                            if sc > wall_gap_score {
                                wall_gap_score = sc;
                                hinge_px = e1;
                                latch_px = e2;
                            }
                        } else if d_l1 <= tol && e2.dist(hinge_px) <= tol {
                            let sc = (1.0 - (gap - r).abs() / (0.5 * r)).clamp(0.4, 1.0);
                            if sc > wall_gap_score {
                                wall_gap_score = sc;
                                latch_px = e1;
                                hinge_px = e2;
                            }
                        }
                    }
                }
            }
        }

        // Require either a clear door leaf OR a clear wall gap so stray arcs aren't false-positived.
        if leaf_seg_opt.is_none() && wall_gap_score < 0.5 {
            continue;
        }

        claimed_arcs.insert(arc_idx);
        if let Some(s_idx) = leaf_seg_opt {
            claimed_segs.insert(s_idx);
        }

        let width_px = if wall_gap_score > 0.5 {
            hinge_px.dist(latch_px)
        } else {
            r
        };

        let v_closed = sub(latch_px, hinge_px);
        let v_open = sub(leaf_tip_px, hinge_px);
        let swing_direction = if cross(v_closed, v_open) >= 0.0 {
            SwingDirection::CounterClockwise
        } else {
            SwingDirection::Clockwise
        };

        let arc_quarter_score = (1.0 - (sweep - FRAC_PI_2).abs() / 0.75).clamp(0.3, 1.0)
            * (1.0 - varc.rms_error_px / 2.0).clamp(0.5, 1.0);
        let raw_score =
            (0.35 * arc_quarter_score + 0.35 * leaf_score + 0.30 * wall_gap_score.max(0.35))
                .clamp(0.0, 1.0);

        let reasons = vec![
            Reason::new(
                "quarter_circle_swing_arc",
                arc_quarter_score,
                format!(
                    "swing arc r={r:.1}px, sweep={:.1} deg, rms={:.2}px",
                    sweep.to_degrees(),
                    varc.rms_error_px
                ),
            ),
            Reason::new(
                "door_leaf_segment",
                leaf_score,
                if leaf_seg_opt.is_some() {
                    "matched straight door leaf from hinge to swing arc tip"
                } else {
                    "no distinct leaf segment; inferred from swing arc + wall gap"
                },
            ),
            Reason::new(
                "host_wall_gap",
                wall_gap_score,
                format!("wall opening gap alignment score={wall_gap_score:.2}"),
            ),
        ];

        let basis = vec![Ref::scan_outline(
            "scan",
            vec![
                [hinge_px.x, hinge_px.y],
                [latch_px.x, latch_px.y],
                [leaf_tip_px.x, leaf_tip_px.y],
            ],
        )];

        let width_m = Val::from_scan(
            width_px / px_per_meter,
            raw_score,
            config.calibration,
            scale_provided,
            basis,
            reasons.clone(),
        );
        let confidence = config.calibration.classify(raw_score);
        let usable = scale_provided && confidence != Confidence::Low;

        let id = format!("door-{}", doors.len() + 1);
        let label = format!("D{}", doors.len() + 1);
        doors.push(TracedDoor {
            id,
            label,
            host_wall_id: None,
            offset_along_wall_m: 0.0,
            hinge_px,
            latch_px,
            leaf_tip_px,
            width_px,
            width_m,
            swing_arc_px: varc.arc,
            swing_direction,
            source: "scan".to_string(),
            confidence,
            confidence_score: raw_score,
            requires_user_confirmation: true,
            usable_for_measurement: usable,
            reasons,
            confirmed: None,
        });
    }

    doors
}

// ============================================================================
// 7. Opening-Bridged Host Wall Consolidation & L / T / X Corner Healing
// ============================================================================

fn bridge_walls_across_openings_and_heal_corners(
    initial_walls: Vec<WallSpan>,
    doors: &mut [TracedDoor],
    windows: &mut [TracedWindow],
    px_per_meter: f64,
    scale_provided: bool,
    config: &RecognitionConfig,
) -> Vec<TracedWall> {
    let mut spans = initial_walls;

    // Collect opening chords `(start, end, is_door, idx)` used to bridge split collinear host walls.
    let mut opening_spans: Vec<(Point2, Point2, bool, usize)> = Vec::new();
    for (di, d) in doors.iter().enumerate() {
        opening_spans.push((d.hinge_px, d.latch_px, true, di));
    }
    for (wi, w) in windows.iter().enumerate() {
        opening_spans.push((w.start_px, w.end_px, false, wi));
    }

    // Iteratively merge collinear same-axis wall spans separated either by a tiny (< 8px) junction break
    // OR by a recognized door/window opening!
    loop {
        let mut merged_any = false;
        let n = spans.len();
        let mut used = vec![false; n];
        let mut next = Vec::with_capacity(n);

        for i in 0..n {
            if used[i] {
                continue;
            }
            let mut cur = spans[i].clone();

            loop {
                let mut changed = false;
                let axis = canonical_axis(cur.start, cur.end);
                let normal = Point2::new(-axis.y, axis.x);
                let cs0 = dot(cur.start, axis);
                let cs1 = dot(cur.end, axis);
                let (c_min, c_max) = if cs0 <= cs1 { (cs0, cs1) } else { (cs1, cs0) };
                let c_lat = 0.5 * (dot(cur.start, normal) + dot(cur.end, normal));

                for j in (i + 1)..n {
                    if used[j] {
                        continue;
                    }
                    let cand = &spans[j];
                    let avg_t = 0.5 * (cur.thickness_px + cand.thickness_px);
                    if (cur.thickness_px - cand.thickness_px).abs() > 0.45 * avg_t + 4.5 {
                        continue;
                    }
                    let min_len = cur.length().min(cand.length());
                    let ang_diff = undirected_angle_diff(cur.angle_rad(), cand.angle_rad());
                    let short_stub_aligned = if min_len <= 3.5 * avg_t
                        && ang_diff <= 12.0f64.to_radians()
                    {
                        // Short pixel-quantized wall stubs have noisy direction angles; allow
                        // merging only when both endpoints stay collinear with the longer wall.
                        let (long_s, long_e, short_s, short_e) = if cur.length() >= cand.length() {
                            (cur.start, cur.end, cand.start, cand.end)
                        } else {
                            (cand.start, cand.end, cur.start, cur.end)
                        };
                        let l_axis = canonical_axis(long_s, long_e);
                        let l_norm = Point2::new(-l_axis.y, l_axis.x);
                        let l_lat = 0.5 * (dot(long_s, l_norm) + dot(long_e, l_norm));
                        let tol = 0.55 * avg_t + 4.0;
                        (dot(short_s, l_norm) - l_lat).abs() <= tol
                            && (dot(short_e, l_norm) - l_lat).abs() <= tol
                    } else {
                        false
                    };
                    if ang_diff > 1.5f64.to_radians() && !short_stub_aligned {
                        continue;
                    }
                    let b_lat = 0.5 * (dot(cand.start, normal) + dot(cand.end, normal));
                    if (b_lat - c_lat).abs() > 0.50 * avg_t + 3.5 {
                        continue;
                    }

                    let bs0 = dot(cand.start, axis);
                    let bs1 = dot(cand.end, axis);
                    let (b_min, b_max) = if bs0 <= bs1 { (bs0, bs1) } else { (bs1, bs0) };

                    let (gap_min, gap_max) = if c_max < b_min {
                        (c_max, b_min)
                    } else if b_max < c_min {
                        (b_max, c_min)
                    } else {
                        (0.0, 0.0)
                    };
                    let gap = gap_max - gap_min;

                    let mut can_bridge = gap <= 1.25 * avg_t + 6.0;
                    if !can_bridge {
                        for &(oa, ob, _, _) in &opening_spans {
                            let omid = oa.midpoint(ob);
                            let olat = (dot(omid, normal) - 0.5 * (c_lat + b_lat)).abs();
                            if olat > avg_t + 10.0 {
                                continue;
                            }
                            let os0 = dot(oa, axis);
                            let os1 = dot(ob, axis);
                            let (o_min, o_max) = if os0 <= os1 { (os0, os1) } else { (os1, os0) };
                            // Bridge if the opening covers the gap between `cur` and `cand`.
                            if o_min <= gap_min + avg_t + 10.0 && o_max >= gap_max - avg_t - 10.0 {
                                can_bridge = true;
                                break;
                            }
                        }
                    }

                    if can_bridge {
                        let new_min = c_min.min(b_min);
                        let new_max = c_max.max(b_max);
                        let w1 = cur.length();
                        let w2 = cand.length();
                        let wsum = (w1 + w2).max(1e-6);
                        let merged_lat = (c_lat * w1 + b_lat * w2) / wsum;
                        cur.start = add(scale(axis, new_min), scale(normal, merged_lat));
                        cur.end = add(scale(axis, new_max), scale(normal, merged_lat));
                        cur.thickness_px = (cur.thickness_px * w1 + cand.thickness_px * w2) / wsum;
                        cur.raw_score = (cur.raw_score * w1 + cand.raw_score * w2) / wsum;
                        if cand.fill_style == WallFillStyle::Hatched {
                            cur.fill_style = WallFillStyle::Hatched;
                        }
                        used[j] = true;
                        changed = true;
                        merged_any = true;
                        break;
                    }
                }
                if !changed {
                    break;
                }
            }

            used[i] = true;
            next.push(cur);
        }

        spans = next;
        if !merged_any {
            break;
        }
    }

    // L / T / X corner healing across non-parallel walls!
    let nw = spans.len();
    let mut joins: Vec<Vec<(JoinEnd, usize, JoinKind, Point2)>> = vec![Vec::new(); nw];

    for i in 0..nw {
        for j in (i + 1)..nw {
            let ang = undirected_angle_diff(spans[i].angle_rad(), spans[j].angle_rad());
            if ang < 6.0f64.to_radians() {
                continue;
            }
            let Some((pt, si, sj)) =
                intersect_lines(spans[i].start, spans[i].end, spans[j].start, spans[j].end)
            else {
                continue;
            };
            let li = spans[i].length();
            let lj = spans[j].length();
            let reach = 1.45 * (0.5 * spans[i].thickness_px + 0.5 * spans[j].thickness_px) + 6.0;

            let i_near_start = si.abs() <= reach;
            let i_near_end = (si - li).abs() <= reach;
            let i_inside = si > reach && si < li - reach;

            let j_near_start = sj.abs() <= reach;
            let j_near_end = (sj - lj).abs() <= reach;
            let j_inside = sj > reach && sj < lj - reach;

            if (i_near_start || i_near_end) && (j_near_start || j_near_end) {
                // L-corner: heal both near endpoints to `pt`!
                let end_i = if si.abs() <= (si - li).abs() {
                    spans[i].start = pt;
                    JoinEnd::Start
                } else {
                    spans[i].end = pt;
                    JoinEnd::End
                };
                let end_j = if sj.abs() <= (sj - lj).abs() {
                    spans[j].start = pt;
                    JoinEnd::Start
                } else {
                    spans[j].end = pt;
                    JoinEnd::End
                };
                joins[i].push((end_i, j, JoinKind::L, pt));
                joins[j].push((end_j, i, JoinKind::L, pt));
            } else if (i_near_start || i_near_end) && j_inside {
                // T-junction: wall `i` terminates on interior of wall `j`.
                let end_i = if si.abs() <= (si - li).abs() {
                    spans[i].start = pt;
                    JoinEnd::Start
                } else {
                    spans[i].end = pt;
                    JoinEnd::End
                };
                joins[i].push((end_i, j, JoinKind::T, pt));
                joins[j].push((JoinEnd::Interior, i, JoinKind::T, pt));
            } else if (j_near_start || j_near_end) && i_inside {
                // T-junction: wall `j` terminates on interior of wall `i`.
                let end_j = if sj.abs() <= (sj - lj).abs() {
                    spans[j].start = pt;
                    JoinEnd::Start
                } else {
                    spans[j].end = pt;
                    JoinEnd::End
                };
                joins[j].push((end_j, i, JoinKind::T, pt));
                joins[i].push((JoinEnd::Interior, j, JoinKind::T, pt));
            } else if i_inside && j_inside {
                // X-junction: interior crossing of two walls.
                joins[i].push((JoinEnd::Interior, j, JoinKind::X, pt));
                joins[j].push((JoinEnd::Interior, i, JoinKind::X, pt));
            }
        }
    }

    // Assign stable IDs to walls and host doors & windows onto their nearest aligned wall!
    let wall_ids: Vec<String> = (0..nw).map(|k| format!("wall-{}", k + 1)).collect();

    for (di, door) in doors.iter_mut().enumerate() {
        let mid = door.hinge_px.midpoint(door.latch_px);
        let door_ang = (door.latch_px.y - door.hinge_px.y).atan2(door.latch_px.x - door.hinge_px.x);
        let mut best_host: Option<(usize, f64, f64)> = None;
        for (wi, w) in spans.iter().enumerate() {
            if undirected_angle_diff(door_ang, w.angle_rad()) > 15.0f64.to_radians() {
                continue;
            }
            let (dist, s_along, _) = point_to_segment_dist(mid, w.start, w.end);
            if dist <= w.thickness_px + 12.0 && best_host.is_none_or(|(_, bd, _)| dist < bd) {
                best_host = Some((wi, dist, s_along));
            }
        }
        if let Some((wi, _, s_along)) = best_host {
            door.host_wall_id = Some(wall_ids[wi].clone());
            let offset_px = (s_along - 0.5 * door.width_px).max(0.0);
            door.offset_along_wall_m = offset_px / px_per_meter;
            spans[wi].hosted_doors.push(di);
        }
    }

    for (wni, win) in windows.iter_mut().enumerate() {
        let mid = win.start_px.midpoint(win.end_px);
        let win_ang = (win.end_px.y - win.start_px.y).atan2(win.end_px.x - win.start_px.x);
        let mut best_host: Option<(usize, f64, f64)> = None;
        for (wi, w) in spans.iter().enumerate() {
            if undirected_angle_diff(win_ang, w.angle_rad()) > 12.0f64.to_radians() {
                continue;
            }
            let (dist, s_along, _) = point_to_segment_dist(mid, w.start, w.end);
            if dist <= w.thickness_px + 10.0 && best_host.is_none_or(|(_, bd, _)| dist < bd) {
                best_host = Some((wi, dist, s_along));
            }
        }
        if let Some((wi, _, s_along)) = best_host {
            win.host_wall_id = Some(wall_ids[wi].clone());
            let offset_px = (s_along - 0.5 * win.width_px).max(0.0);
            win.offset_along_wall_m = offset_px / px_per_meter;
            spans[wi].hosted_windows.push(wni);
        }
    }

    // Build final `TracedWall` records.
    let mut traced_walls = Vec::with_capacity(nw);
    for (i, w) in spans.into_iter().enumerate() {
        let id = wall_ids[i].clone();
        let label = format!("W{}", i + 1);
        let wall_joins: Vec<WallJoin> = joins[i]
            .iter()
            .map(|(at, other_idx, kind, pt)| WallJoin {
                at: *at,
                wall: wall_ids[*other_idx].clone(),
                kind: *kind,
                point_px: *pt,
            })
            .collect();

        let join_bonus = if !wall_joins.is_empty() { 0.08 } else { 0.0 };
        let final_score = (w.raw_score + join_bonus).clamp(0.0, 1.0);
        let confidence = config.calibration.classify(final_score);
        let usable = scale_provided && confidence != Confidence::Low;

        let mut hosted_opening_ids = Vec::new();
        for &di in &w.hosted_doors {
            hosted_opening_ids.push(doors[di].id.clone());
        }
        for &wi in &w.hosted_windows {
            hosted_opening_ids.push(windows[wi].id.clone());
        }

        let basis = vec![Ref::scan_outline(
            "scan",
            vec![[w.start.x, w.start.y], [w.end.x, w.end.y]],
        )];
        let thickness_m = Val::from_scan(
            w.thickness_px / px_per_meter,
            final_score,
            config.calibration,
            scale_provided,
            basis.clone(),
            w.reasons.clone(),
        );
        let length_m = Val::from_scan(
            w.start.dist(w.end) / px_per_meter,
            final_score,
            config.calibration,
            scale_provided,
            basis,
            w.reasons.clone(),
        );

        traced_walls.push(TracedWall {
            id,
            label,
            start_px: w.start,
            end_px: w.end,
            start_m: Point2::new(w.start.x / px_per_meter, w.start.y / px_per_meter),
            end_m: Point2::new(w.end.x / px_per_meter, w.end.y / px_per_meter),
            thickness_px: w.thickness_px,
            thickness_m,
            length_m,
            fill_style: w.fill_style,
            joins: wall_joins,
            hosted_opening_ids,
            source: "scan".to_string(),
            confidence,
            confidence_score: final_score,
            requires_user_confirmation: true,
            usable_for_measurement: usable,
            reasons: w.reasons,
            confirmed: None,
        });
    }

    traced_walls
}

// ============================================================================
// 8. Closed Room Detection via Connected Components on Wall-Sealed Mask
// ============================================================================

fn draw_thick_barrier_segment(
    barrier: &mut [u16],
    w: usize,
    h: usize,
    a: Point2,
    b: Point2,
    half_thick: f64,
    wall_tag: u16,
) {
    let min_x = (a.x.min(b.x) - half_thick - 1.0).floor().max(0.0) as usize;
    let max_x = (a.x.max(b.x) + half_thick + 1.0).ceil().min((w - 1) as f64) as usize;
    let min_y = (a.y.min(b.y) - half_thick - 1.0).floor().max(0.0) as usize;
    let max_y = (a.y.max(b.y) + half_thick + 1.0).ceil().min((h - 1) as f64) as usize;

    let r2 = half_thick * half_thick;
    let ab = sub(b, a);
    let len2 = dot(ab, ab);

    for y in min_y..=max_y {
        let py = y as f64;
        for x in min_x..=max_x {
            let p = Point2::new(x as f64, py);
            let d2 = if len2 < 1e-9 {
                p.dist_sq(a)
            } else {
                let t = (dot(sub(p, a), ab) / len2).clamp(0.0, 1.0);
                p.dist_sq(add(a, scale(ab, t)))
            };
            if d2 <= r2 {
                barrier[y * w + x] = wall_tag;
            }
        }
    }
}

/// Traces ordered outer boundary contour of component `label_id` using Moore-Neighbor tracing
/// with Jacob's stopping criterion.
fn trace_component_contour(
    labels: &[i32],
    w: usize,
    h: usize,
    label_id: i32,
    start: (usize, usize),
) -> Vec<Point2> {
    const DIRS: [(i32, i32); 8] = [
        (1, 0),
        (1, 1),
        (0, 1),
        (-1, 1),
        (-1, 0),
        (-1, -1),
        (0, -1),
        (1, -1),
    ];

    let start_pos = (start.0 as i32, start.1 as i32);
    // Entered `start` from West `(start.0 - 1, start.1)`, which is direction index 4 `(-1, 0)`.
    let start_backtrack = 4usize;
    let mut contour = Vec::with_capacity(256);
    let mut cur = start_pos;
    let mut backtrack_dir = start_backtrack;
    let max_iters = w * h * 2;

    for _ in 0..max_iters {
        contour.push(Point2::new(cur.0 as f64, cur.1 as f64));
        let mut found_next = None;
        for step in 1..=8 {
            let d_idx = (backtrack_dir + step) % 8;
            let nx = cur.0 + DIRS[d_idx].0;
            let ny = cur.1 + DIRS[d_idx].1;
            if nx >= 0
                && ny >= 0
                && (nx as usize) < w
                && (ny as usize) < h
                && labels[(ny as usize) * w + (nx as usize)] == label_id
            {
                // Direction from `next` to the background pixel just before `next` in `cur`'s CW scan.
                let next_backtrack = if d_idx % 2 == 0 {
                    (d_idx + 6) % 8
                } else {
                    (d_idx + 5) % 8
                };
                found_next = Some(((nx, ny), next_backtrack));
                break;
            }
        }
        let Some((next_pos, next_backtrack)) = found_next else {
            break;
        };
        if next_pos == start_pos && next_backtrack == start_backtrack && contour.len() > 2 {
            break;
        }
        if next_pos == start_pos && contour.len() > 4 && backtrack_dir == start_backtrack {
            break;
        }
        cur = next_pos;
        backtrack_dir = next_backtrack;
    }

    contour
}

#[allow(clippy::too_many_arguments)]
fn detect_rooms(
    width: u32,
    height: u32,
    walls: &[TracedWall],
    doors: &[TracedDoor],
    windows: &[TracedWindow],
    px_per_meter: f64,
    scale_provided: bool,
    config: &RecognitionConfig,
) -> Vec<TracedRoom> {
    let w = width as usize;
    let h = height as usize;
    if w < 8 || h < 8 || walls.is_empty() {
        return Vec::new();
    }

    // `barrier[idx] == 0` is open room/exterior space; `> 0` is `1 + wall_index` (or `u16::MAX` for unhosted opening seal).
    let mut barrier = vec![0u16; w * h];
    for (wi, wall) in walls.iter().enumerate() {
        let half_t = (0.5 * wall.thickness_px).max(2.0) + 1.0;
        let tag = ((wi + 1).min(u16::MAX as usize - 1)) as u16;
        draw_thick_barrier_segment(&mut barrier, w, h, wall.start_px, wall.end_px, half_t, tag);
    }
    for d in doors {
        if d.host_wall_id.is_none() {
            draw_thick_barrier_segment(&mut barrier, w, h, d.hinge_px, d.latch_px, 3.0, u16::MAX);
        }
    }
    for win in windows {
        if win.host_wall_id.is_none() {
            draw_thick_barrier_segment(
                &mut barrier,
                w,
                h,
                win.start_px,
                win.end_px,
                (0.5 * win.wall_thickness_px).max(3.0),
                u16::MAX,
            );
        }
    }

    // Labels: `0` = unvisited, `-1` = barrier, `-2` = exterior background, `>= 1` = interior room ID.
    let mut labels = vec![0i32; w * h];
    for i in 0..w * h {
        if barrier[i] != 0 {
            labels[i] = -1;
        }
    }

    let mut queue = VecDeque::with_capacity(w * 4);
    let enqueue_if_open =
        |x: usize, y: usize, labels: &mut [i32], q: &mut VecDeque<(usize, usize)>| {
            let idx = y * w + x;
            if labels[idx] == 0 {
                labels[idx] = -2;
                q.push_back((x, y));
            }
        };

    for x in 0..w {
        enqueue_if_open(x, 0, &mut labels, &mut queue);
        enqueue_if_open(x, h - 1, &mut labels, &mut queue);
    }
    for y in 0..h {
        enqueue_if_open(0, y, &mut labels, &mut queue);
        enqueue_if_open(w - 1, y, &mut labels, &mut queue);
    }

    const NEIGH4: [(i32, i32); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];
    while let Some((cx, cy)) = queue.pop_front() {
        for &(dx, dy) in &NEIGH4 {
            let nx = cx as i32 + dx;
            let ny = cy as i32 + dy;
            if nx >= 0 && ny >= 0 && (nx as usize) < w && (ny as usize) < h {
                let nidx = (ny as usize) * w + (nx as usize);
                if labels[nidx] == 0 {
                    labels[nidx] = -2;
                    queue.push_back((nx as usize, ny as usize));
                }
            }
        }
    }

    let mut rooms = Vec::new();
    let mut next_label = 1i32;

    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let idx = y * w + x;
            if labels[idx] != 0 {
                continue;
            }
            let room_label = next_label;
            next_label += 1;
            labels[idx] = room_label;
            queue.push_back((x, y));

            let mut pixel_count = 0usize;
            let mut touching_walls: BTreeSet<usize> = BTreeSet::new();

            while let Some((cx, cy)) = queue.pop_front() {
                pixel_count += 1;
                for &(dx, dy) in &NEIGH4 {
                    let nx = cx as i32 + dx;
                    let ny = cy as i32 + dy;
                    if nx >= 0 && ny >= 0 && (nx as usize) < w && (ny as usize) < h {
                        let nidx = (ny as usize) * w + (nx as usize);
                        if labels[nidx] == 0 {
                            labels[nidx] = room_label;
                            queue.push_back((nx as usize, ny as usize));
                        } else if labels[nidx] == -1 {
                            let tag = barrier[nidx];
                            if (1..u16::MAX).contains(&tag) && (tag as usize - 1) < walls.len() {
                                touching_walls.insert(tag as usize - 1);
                            }
                        }
                    }
                }
            }

            let area_px2 = pixel_count as f64;
            if area_px2 < config.min_room_area_px2 || touching_walls.len() < 3 {
                continue;
            }

            let raw_contour = trace_component_contour(&labels, w, h, room_label, (x, y));
            let dp_tol = (2.8 * (config.min_wall_length_px / 14.0)).clamp(1.5, 6.0);
            let mut simplified = douglas_peucker(&raw_contour, dp_tol);
            if simplified.len() > 3 && simplified.first() == simplified.last() {
                simplified.pop();
            }

            let polygon_m: Vec<Point2> = simplified
                .iter()
                .map(|p| Point2::new(p.x / px_per_meter, p.y / px_per_meter))
                .collect();

            let bounding_wall_ids: Vec<String> = touching_walls
                .iter()
                .map(|&wi| walls[wi].id.clone())
                .collect();

            let mean_wall_score = touching_walls
                .iter()
                .map(|&wi| walls[wi].confidence_score)
                .sum::<f64>()
                / (touching_walls.len() as f64);
            let raw_score = (0.85 * mean_wall_score + 0.15).clamp(0.0, 1.0);
            let confidence = config.calibration.classify(raw_score);
            let usable = scale_provided && confidence != Confidence::Low;

            let reasons = vec![Reason::new(
                "sealed_wall_component",
                raw_score,
                format!(
                    "closed interior region bounded by {} walls, area={area_px2:.0}px^2",
                    bounding_wall_ids.len()
                ),
            )];
            let basis = vec![Ref::scan_outline(
                "scan",
                simplified.iter().map(|p| [p.x, p.y]).collect(),
            )];

            let area_m2_val = area_px2 / (px_per_meter * px_per_meter);
            let area_m2 = Val::from_scan(
                area_m2_val,
                raw_score,
                config.calibration,
                scale_provided,
                basis,
                reasons.clone(),
            );

            let id = format!("room-{}", rooms.len() + 1);
            let label = format!("R{}", rooms.len() + 1);

            rooms.push(TracedRoom {
                id,
                label,
                polygon_px: simplified,
                polygon_m,
                area_px2,
                area_m2,
                bounding_wall_ids,
                source: "scan".to_string(),
                confidence,
                confidence_score: raw_score,
                requires_user_confirmation: true,
                usable_for_measurement: usable,
                reasons,
                confirmed: None,
            });
        }
    }

    rooms
}

// ============================================================================
// 9. CanonicalDocument & FileReport Assembly
// ============================================================================

fn build_canonical_document_and_report(
    trace: &ScanTraceResult,
    format_name: &str,
    sheet_name: &str,
) -> (CanonicalDocument, FileReport) {
    let layers = vec![
        LayerRecord {
            id: "A-WALL-SCAN".to_string(),
            name: "A-WALL-SCAN".to_string(),
            color_rgba: [30, 30, 30, 255],
            line_weight_mm: 0.35,
            linetype: "CONTINUOUS".to_string(),
            visible: true,
            locked: false,
            frozen: false,
            plottable: true,
        },
        LayerRecord {
            id: "A-DOOR-SCAN".to_string(),
            name: "A-DOOR-SCAN".to_string(),
            color_rgba: [180, 95, 30, 255],
            line_weight_mm: 0.20,
            linetype: "CONTINUOUS".to_string(),
            visible: true,
            locked: false,
            frozen: false,
            plottable: true,
        },
        LayerRecord {
            id: "A-GLAZ-SCAN".to_string(),
            name: "A-GLAZ-SCAN".to_string(),
            color_rgba: [25, 130, 196, 255],
            line_weight_mm: 0.18,
            linetype: "CONTINUOUS".to_string(),
            visible: true,
            locked: false,
            frozen: false,
            plottable: true,
        },
        LayerRecord {
            id: "A-STRS-SCAN".to_string(),
            name: "A-STRS-SCAN".to_string(),
            color_rgba: [106, 76, 147, 255],
            line_weight_mm: 0.20,
            linetype: "CONTINUOUS".to_string(),
            visible: true,
            locked: false,
            frozen: false,
            plottable: true,
        },
        LayerRecord {
            id: "A-UNCL-SCAN".to_string(),
            name: "A-UNCL-SCAN".to_string(),
            color_rgba: [140, 140, 140, 255],
            line_weight_mm: 0.15,
            linetype: "CONTINUOUS".to_string(),
            visible: true,
            locked: false,
            frozen: false,
            plottable: true,
        },
    ];

    let ppm = trace.px_per_meter;
    let mut drafting = Vec::new();
    let mut report_items = Vec::new();
    let mut understood = 0usize;
    let mut kept_opaque = 0usize;

    let storey_id = "storey-0".to_string();
    let storeys = vec![StoreyRecord {
        id: storey_id.clone(),
        name: LocalizedText {
            he: "קומת סריקה (טיוטה לאישור)".to_string(),
            en: "Scanned Plan Storey (Draft for Confirmation)".to_string(),
        },
        order: 0,
        elevation: Val::unconfirmed_default(
            0.0,
            "2D raster plan scan contains no section elevation",
        ),
        floor_to_floor: Val::unconfirmed_default(
            2.80,
            "default placeholder; heights cannot be measured from a 2D plan scan",
        ),
        plan_transform: [1.0 / ppm, 0.0, 0.0, 1.0 / ppm, 0.0, 0.0],
        heights_confirmed: false,
    }];

    // Walls -> BuildingWall + DraftingRecord
    let mut building_walls = Vec::with_capacity(trace.walls.len());
    for w in &trace.walls {
        understood += 1;
        let axis_curve = Curve2::Line {
            start: [w.start_m.x, w.start_m.y],
            end: [w.end_m.x, w.end_m.y],
        };
        let refs = vec![Ref::scan_outline(
            sheet_name,
            vec![[w.start_px.x, w.start_px.y], [w.end_px.x, w.end_px.y]],
        )];

        let mut ext = BTreeMap::new();
        ext.insert("source".to_string(), serde_json::json!("scan"));
        ext.insert("confidence".to_string(), serde_json::json!(w.confidence));
        ext.insert(
            "requires_user_confirmation".to_string(),
            serde_json::json!(w.requires_user_confirmation),
        );
        ext.insert(
            "usable_for_measurement".to_string(),
            serde_json::json!(w.usable_for_measurement),
        );

        drafting.push(DraftingRecord {
            id: format!("draft-{}", w.id),
            record_type: "Line".to_string(),
            layer_id: "A-WALL-SCAN".to_string(),
            geometry: axis_curve.clone(),
            refs: refs.clone(),
            original_blob_key: None,
            lock: None,
            ext,
        });

        let joins = w
            .joins
            .iter()
            .map(|j| BuildingWallJoin {
                at: match j.at {
                    JoinEnd::Start => "start".to_string(),
                    JoinEnd::End => "end".to_string(),
                    JoinEnd::Interior => "interior".to_string(),
                },
                wall: j.wall.clone(),
                kind: match j.kind {
                    JoinKind::L => "L".to_string(),
                    JoinKind::T => "T".to_string(),
                    JoinKind::X => "X".to_string(),
                },
            })
            .collect();

        building_walls.push(BuildingWall {
            id: w.id.clone(),
            label: w.label.clone(),
            storey: storey_id.clone(),
            axis: vec![axis_curve],
            thickness: w.thickness_m.clone(),
            base: Val::unconfirmed_default(0.0, "plan scan base"),
            height: Val::unconfirmed_default(
                2.70,
                "unconfirmed height; requires section or user input",
            ),
            exterior: Val::from_scan(
                w.thickness_m.value >= 0.18,
                (w.confidence_score * 0.75).min(0.70),
                ClassifierCalibration::default(),
                trace.scale_user_provided,
                refs.clone(),
                vec![Reason::new(
                    "thickness_heuristic",
                    0.65,
                    "wall exterior/role judgement from raster thickness requires user confirmation",
                )],
            ),
            role: Val::from_scan(
                "unknown".to_string(),
                0.30,
                ClassifierCalibration::default(),
                false,
                refs.clone(),
                vec![Reason::new(
                    "structural_role_unknown_from_scan",
                    0.30,
                    "structural vs partition role cannot be confirmed from raster alone",
                )],
            ),
            joins,
            refs,
            lock: None,
        });

        report_items.push(ReportItem {
            status: "understood".to_string(),
            handle: w.id.clone(),
            entity_type: "WALL".to_string(),
            sheet: sheet_name.to_string(),
            message_he: format!(
                "קיר נסרק ({:?}) בביטחון {:?} — דורש אישור משתמש לפני מדידה מחייבת",
                w.fill_style, w.confidence
            ),
            message_en: format!(
                "Traced wall ({:?}) with {:?} confidence — requires user confirmation",
                w.fill_style, w.confidence
            ),
        });
    }

    // Doors & Windows -> BuildingOpening + DraftingRecord
    let mut openings = Vec::with_capacity(trace.doors.len() + trace.windows.len());
    for d in &trace.doors {
        understood += 1;
        let refs = vec![Ref::scan_outline(
            sheet_name,
            vec![
                [d.hinge_px.x, d.hinge_px.y],
                [d.latch_px.x, d.latch_px.y],
                [d.leaf_tip_px.x, d.leaf_tip_px.y],
            ],
        )];

        let mut ext = BTreeMap::new();
        ext.insert("source".to_string(), serde_json::json!("scan"));
        ext.insert("confidence".to_string(), serde_json::json!(d.confidence));
        ext.insert(
            "requires_user_confirmation".to_string(),
            serde_json::json!(d.requires_user_confirmation),
        );
        ext.insert(
            "usable_for_measurement".to_string(),
            serde_json::json!(d.usable_for_measurement),
        );

        drafting.push(DraftingRecord {
            id: format!("draft-{}-arc", d.id),
            record_type: "Arc".to_string(),
            layer_id: "A-DOOR-SCAN".to_string(),
            geometry: Curve2::Arc {
                center: [d.swing_arc_px.center.x / ppm, d.swing_arc_px.center.y / ppm],
                radius: d.swing_arc_px.radius / ppm,
                start_angle_rad: d.swing_arc_px.start_angle_rad,
                end_angle_rad: d.swing_arc_px.end_angle_rad,
                ccw: d.swing_arc_px.ccw,
            },
            refs: refs.clone(),
            original_blob_key: None,
            lock: None,
            ext,
        });

        let door_mid_px = d.hinge_px.midpoint(d.latch_px);
        let door_rot_deg = (d.latch_px.y - d.hinge_px.y)
            .atan2(d.latch_px.x - d.hinge_px.x)
            .to_degrees();
        openings.push(BuildingOpening {
            id: d.id.clone(),
            label: d.label.clone(),
            storey: storey_id.clone(),
            host: d
                .host_wall_id
                .clone()
                .unwrap_or_else(|| "unhosted".to_string()),
            offset: d.offset_along_wall_m,
            kind: "door".to_string(),
            width: d.width_m.clone(),
            clear_width: None, // clear width is never assumed from nominal opening width!
            height: Val::unconfirmed_default(2.10, "door height not readable from 2D plan scan"),
            sill: Val::unconfirmed_default(0.0, "door sill"),
            swing: Some(SwingRecord {
                hinge: [d.hinge_px.x / ppm, d.hinge_px.y / ppm],
                direction: d.swing_direction,
                angle_rad: d.swing_arc_px.sweep_rad,
            }),
            derived_center: Some([door_mid_px.x / ppm, door_mid_px.y / ppm]),
            derived_rotation_deg: Some(door_rot_deg),
            refs,
            lock: None,
        });

        report_items.push(ReportItem {
            status: "understood".to_string(),
            handle: d.id.clone(),
            entity_type: "DOOR".to_string(),
            sheet: sheet_name.to_string(),
            message_he: format!(
                "דלת זוהתה עם קשת פתיחה בביטחון {:?} — דורש אישור משתמש",
                d.confidence
            ),
            message_en: format!(
                "Recognized door with swing arc ({:?} confidence) — requires user confirmation",
                d.confidence
            ),
        });
    }

    for win in &trace.windows {
        understood += 1;
        let refs = vec![Ref::scan_outline(
            sheet_name,
            vec![
                [win.start_px.x, win.start_px.y],
                [win.end_px.x, win.end_px.y],
            ],
        )];
        let mut ext = BTreeMap::new();
        ext.insert("source".to_string(), serde_json::json!("scan"));
        ext.insert("confidence".to_string(), serde_json::json!(win.confidence));
        ext.insert(
            "requires_user_confirmation".to_string(),
            serde_json::json!(win.requires_user_confirmation),
        );
        ext.insert(
            "usable_for_measurement".to_string(),
            serde_json::json!(win.usable_for_measurement),
        );

        drafting.push(DraftingRecord {
            id: format!("draft-{}", win.id),
            record_type: "Line".to_string(),
            layer_id: "A-GLAZ-SCAN".to_string(),
            geometry: Curve2::Line {
                start: [win.start_px.x / ppm, win.start_px.y / ppm],
                end: [win.end_px.x / ppm, win.end_px.y / ppm],
            },
            refs: refs.clone(),
            original_blob_key: None,
            lock: None,
            ext,
        });

        let win_mid_px = win.start_px.midpoint(win.end_px);
        let win_rot_deg = (win.end_px.y - win.start_px.y)
            .atan2(win.end_px.x - win.start_px.x)
            .to_degrees();
        openings.push(BuildingOpening {
            id: win.id.clone(),
            label: win.label.clone(),
            storey: storey_id.clone(),
            host: win
                .host_wall_id
                .clone()
                .unwrap_or_else(|| "unhosted".to_string()),
            offset: win.offset_along_wall_m,
            kind: "window".to_string(),
            width: win.width_m.clone(),
            clear_width: None,
            height: Val::unconfirmed_default(1.20, "window height not readable from 2D plan scan"),
            sill: Val::unconfirmed_default(0.90, "window sill not readable from 2D plan scan"),
            swing: None,
            derived_center: Some([win_mid_px.x / ppm, win_mid_px.y / ppm]),
            derived_rotation_deg: Some(win_rot_deg),
            refs,
            lock: None,
        });

        report_items.push(ReportItem {
            status: "understood".to_string(),
            handle: win.id.clone(),
            entity_type: "WINDOW".to_string(),
            sheet: sheet_name.to_string(),
            message_he: format!(
                "חלון זוהה ({} קווי זיגוג מקבילים) בביטחון {:?} — דורש אישור משתמש",
                win.glazing_line_count, win.confidence
            ),
            message_en: format!(
                "Recognized window ({} parallel glazing lines, {:?} confidence) — requires user confirmation",
                win.glazing_line_count, win.confidence
            ),
        });
    }

    // Stairs -> BuildingStair
    let mut stairs = Vec::with_capacity(trace.stairs.len());
    for st in &trace.stairs {
        understood += 1;
        let refs = vec![Ref::scan_outline(
            sheet_name,
            vec![
                [st.bbox_px.min.x, st.bbox_px.min.y],
                [st.bbox_px.max.x, st.bbox_px.max.y],
            ],
        )];
        stairs.push(BuildingStair {
            id: st.id.clone(),
            label: st.label.clone(),
            storey: storey_id.clone(),
            to_storey: None,
            flights: vec![StairFlight {
                start: [st.start_px.x / ppm, st.start_px.y / ppm],
                end: [st.end_px.x / ppm, st.end_px.y / ppm],
                riser_count: st.riser_count,
                tread_count: st.tread_count,
            }],
            riser: Val::unconfirmed_default(0.17, "riser height requires section elevation"),
            tread: st.tread_m.clone(),
            width: st.width_m.clone(),
            refs,
            lock: None,
        });

        report_items.push(ReportItem {
            status: "understood".to_string(),
            handle: st.id.clone(),
            entity_type: "STAIR".to_string(),
            sheet: sheet_name.to_string(),
            message_he: format!(
                "גרם מדרגות זוהה ({} שלחים) בביטחון {:?} — דורש אישור משתמש",
                st.tread_count, st.confidence
            ),
            message_en: format!(
                "Recognized stair flight ({} treads, {:?} confidence) — requires user confirmation",
                st.tread_count, st.confidence
            ),
        });
    }

    // Rooms -> BuildingSpace
    let mut spaces = Vec::with_capacity(trace.rooms.len());
    for rm in &trace.rooms {
        understood += 1;
        let refs = vec![Ref::scan_outline(
            sheet_name,
            rm.polygon_px.iter().map(|p| [p.x, p.y]).collect(),
        )];
        let boundary = rm
            .bounding_wall_ids
            .iter()
            .map(|wid| SpaceBoundaryEdge {
                wall: wid.clone(),
                side: "left".to_string(),
            })
            .collect();

        let detected_use = crate::ocr::classify_scan_room_label(&rm.label);
        let room_use = if let Some(uk) = detected_use {
            Val::from_scan(
                uk.to_string(),
                0.70,
                ClassifierCalibration::default(),
                true,
                refs.clone(),
                vec![Reason::new(
                    "ocr_room_label",
                    0.70,
                    format!(
                        "OCR label '{}' suggests '{uk}' (requires confirmation)",
                        rm.label
                    ),
                )],
            )
        } else {
            Val::unconfirmed_default(
                "unspecified".to_string(),
                "room label requires user or OCR input",
            )
        };
        spaces.push(BuildingSpace {
            id: rm.id.clone(),
            label: rm.label.clone(),
            storey: storey_id.clone(),
            name: rm.label.clone(),
            boundary,
            polygon: rm.polygon_m.iter().map(|p| [p.x, p.y]).collect(),
            area_m2: rm.area_m2.value,
            measured_area_m2: rm.area_m2.clone(),
            room_use,
            ceiling: Val::unconfirmed_default(2.65, "ceiling height requires section confirmation"),
            stated_area: None,
            refs,
            lock: None,
        });
    }

    // Unclassified primitives stay as drafting lines/arcs (never dropped silently).
    for (uidx, prim) in trace.unclassified.iter().enumerate() {
        kept_opaque += 1;
        let mut ext = BTreeMap::new();
        ext.insert("source".to_string(), serde_json::json!("scan"));
        ext.insert("confidence".to_string(), serde_json::json!(Confidence::Low));
        ext.insert(
            "requires_user_confirmation".to_string(),
            serde_json::json!(true),
        );
        ext.insert(
            "usable_for_measurement".to_string(),
            serde_json::json!(false),
        );

        match prim {
            UnclassifiedPrimitive::Line {
                start_px, end_px, ..
            } => {
                drafting.push(DraftingRecord {
                    id: format!("unclassified-line-{}", uidx + 1),
                    record_type: "Line".to_string(),
                    layer_id: "A-UNCL-SCAN".to_string(),
                    geometry: Curve2::Line {
                        start: [start_px.x / ppm, start_px.y / ppm],
                        end: [end_px.x / ppm, end_px.y / ppm],
                    },
                    refs: vec![Ref::scan_outline(
                        sheet_name,
                        vec![[start_px.x, start_px.y], [end_px.x, end_px.y]],
                    )],
                    original_blob_key: None,
                    lock: None,
                    ext,
                });
            }
            UnclassifiedPrimitive::Arc { arc_px, .. } => {
                drafting.push(DraftingRecord {
                    id: format!("unclassified-arc-{}", uidx + 1),
                    record_type: "Arc".to_string(),
                    layer_id: "A-UNCL-SCAN".to_string(),
                    geometry: Curve2::Arc {
                        center: [arc_px.center.x / ppm, arc_px.center.y / ppm],
                        radius: arc_px.radius / ppm,
                        start_angle_rad: arc_px.start_angle_rad,
                        end_angle_rad: arc_px.end_angle_rad,
                        ccw: arc_px.ccw,
                    },
                    refs: vec![Ref::scan_outline(
                        sheet_name,
                        vec![[arc_px.center.x, arc_px.center.y]],
                    )],
                    original_blob_key: None,
                    lock: None,
                    ext,
                });
            }
        }
    }

    let mut warnings = vec![
        "כל הרכיבים שנסרקו מתמונה מסומנים requires_user_confirmation=true; פריטים בביטחון נמוך אינם משמשים למדידה ללא אישור אנושי."
            .to_string(),
        "All scan-traced elements carry requires_user_confirmation=true; low-confidence items have usable_for_measurement=false until confirmed by a person."
            .to_string(),
    ];
    if !trace.scale_user_provided {
        warnings.push(
            "קנה המידה (px_per_meter) לא אושר על ידי משתמש — כל המדידות חסומות עד לאישור קנה מידה."
                .to_string(),
        );
    }

    let doc = CanonicalDocument {
        schema_version: 1,
        engine_version: ENGINE_VERSION.to_string(),
        units: "m".to_string(),
        survey_offset: [0.0, 0.0, 0.0],
        tolerance_m: 0.001,
        layers,
        drafting,
        shapes: Vec::new(),
        definitions: Vec::new(),
        instances: Vec::new(),
        building: BuildingModel {
            storeys,
            walls: building_walls,
            openings,
            slabs: Vec::new(),
            roofs: Vec::new(),
            stairs,
            spaces,
        },
    };

    let report = FileReport {
        codec: "nimer-scan-cad".to_string(),
        codec_version: ENGINE_VERSION.to_string(),
        format: format_name.to_string(),
        format_version: "raster-2d".to_string(),
        operation: "trace".to_string(),
        counts: ReportCounts {
            understood,
            kept_opaque,
            approximated: 0,
            lost: 0,
        },
        items: report_items,
        font_substitutions: Vec::new(),
        warnings,
    };

    (doc, report)
}

/// Executes architectural symbol recognition, wall pairing, corner healing, and closed-room
/// extraction on preprocessed and vectorized scan primitives.
pub fn recognize_plan(
    pre: &PreprocessOutput,
    vec_out: &VectorizeOutput,
    px_per_meter: f64,
    scale_user_provided: bool,
    format_name: &str,
    sheet_name: &str,
    config: &RecognitionConfig,
) -> ScanTraceBundle {
    let tol_scale = (config.min_wall_length_px / 14.0).clamp(0.4, 8.0);
    let consolidated_segs = consolidate_collinear_segments(
        &vec_out.segments,
        config.min_solid_wall_thickness_px,
        5.5 * tol_scale,
        tol_scale,
    );

    let mut claimed_segs: BTreeSet<usize> = BTreeSet::new();
    let mut claimed_arcs: BTreeSet<usize> = BTreeSet::new();

    // 1. Stairs first (claims treads, stringers, and walking-line arrow).
    let detected_stairs = detect_stairs(
        &consolidated_segs,
        &pre.binary,
        px_per_meter,
        scale_user_provided,
        config,
    );
    let mut stairs = Vec::with_capacity(detected_stairs.len());
    for ds in detected_stairs {
        claimed_segs.extend(ds.claimed_segments);
        stairs.push(ds.stair);
    }

    // 2. Initial solid & paired double-line / hatched wall spans.
    let initial_walls =
        extract_initial_wall_spans(&consolidated_segs, &pre.binary, &mut claimed_segs, config);

    // 3. Windows (gap-spanning & hollow-wall-embedded triple/quadruple glazing lines).
    let mut windows = detect_windows(
        &consolidated_segs,
        &initial_walls,
        &pre.binary,
        &mut claimed_segs,
        px_per_meter,
        scale_user_provided,
        config,
    );

    // 4. Doors (quarter-circle swing arc + leaf line + host wall opening gap).
    let mut doors = detect_doors(
        &vec_out.arcs,
        &consolidated_segs,
        &initial_walls,
        &mut claimed_segs,
        &mut claimed_arcs,
        px_per_meter,
        scale_user_provided,
        config,
    );

    // 5. Bridge split collinear host walls across doors & windows and heal L/T/X corners!
    let walls = bridge_walls_across_openings_and_heal_corners(
        initial_walls,
        &mut doors,
        &mut windows,
        px_per_meter,
        scale_user_provided,
        config,
    );

    // 6. Closed room connected-component extraction on the wall-sealed plan mask.
    let mut rooms = detect_rooms(
        pre.binary.width,
        pre.binary.height,
        &walls,
        &doors,
        &windows,
        px_per_meter,
        scale_user_provided,
        config,
    );

    // 6b. Clean-room Hebrew/English OCR (optional tesseract `heb+eng`, built-in template fallback).
    let ocr_texts = crate::ocr::recognize_text_lines(&pre.deskewed_gray, &pre.binary);
    let scale_hint = crate::ocr::extract_scale_hint(&ocr_texts);
    for rm in &mut rooms {
        if let Some(lbl) = ocr_texts.iter().find(|ln| {
            point_in_polygon_px(ln.center_px, &rm.polygon_px)
                && crate::ocr::classify_scan_room_label(&ln.text).is_some()
        }) {
            rm.label = lbl.text.clone();
        }
    }

    // 7. Preserve remaining unclaimed lines/arcs in `unclassified` so nothing disappears silently.
    let mut unclassified = Vec::new();
    for (idx, seg) in consolidated_segs.iter().enumerate() {
        if !claimed_segs.contains(&idx) && seg.length() >= 8.0 * tol_scale {
            unclassified.push(UnclassifiedPrimitive::Line {
                start_px: seg.start,
                end_px: seg.end,
                thickness_px: seg.thickness_px,
            });
        }
    }
    for (idx, varc) in vec_out.arcs.iter().enumerate() {
        if !claimed_arcs.contains(&idx) {
            unclassified.push(UnclassifiedPrimitive::Arc {
                arc_px: varc.arc,
                thickness_px: varc.thickness_px,
            });
        }
    }

    let trace = ScanTraceResult {
        engine_version: ENGINE_VERSION.to_string(),
        px_per_meter,
        scale_user_provided,
        preprocess: pre.metrics.clone(),
        vectorize: vec_out.metrics.clone(),
        walls,
        doors,
        windows,
        stairs,
        rooms,
        unclassified,
        ocr_texts,
        scale_hint,
    };

    let (document, report) = build_canonical_document_and_report(&trace, format_name, sheet_name);

    ScanTraceBundle {
        trace,
        document,
        report,
    }
}

fn point_in_polygon_px(pt: Point2, poly: &[Point2]) -> bool {
    if poly.len() < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = poly.len() - 1;
    for i in 0..poly.len() {
        let pi = poly[i];
        let pj = poly[j];
        let crosses = (pi.y > pt.y) != (pj.y > pt.y);
        if crosses {
            let x_int = (pj.x - pi.x) * (pt.y - pi.y) / (pj.y - pi.y) + pi.x;
            if pt.x < x_int {
                inside = !inside;
            }
        }
        j = i;
    }
    inside
}
