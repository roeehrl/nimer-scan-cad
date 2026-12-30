// Copyright 2026 Nimer Contributors
// SPDX-License-Identifier: Apache-2.0

//! Topological 1-pixel thinning (Zhang-Suen & Guo-Hall), exact 2D Euclidean
//! distance transform, junction-graph extraction with EDT-ball spur pruning,
//! Douglas-Peucker polyline simplification, Kåsa & Pratt least-squares
//! algebraic circle/arc fitting, and Manhattan/orthogonal axis regularization.

use crate::preprocess::BinaryMask;
use crate::types::{ArcGeom, Point2, VectorizeMetrics};
use serde::{Deserialize, Serialize};
use std::collections::{HashSet, VecDeque};
use std::f64::consts::{FRAC_PI_2, PI, TAU};

/// Choice of 1-pixel topological thinning algorithm.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ThinningMethod {
    ZhangSuen,
    GuoHall,
}

/// Configuration for skeletonization, arc/line fitting, and axis regularization.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VectorizeConfig {
    pub thinning: ThinningMethod,
    /// Minimum dead-end spur length in pixels to prune at junctions (scaled dynamically
    /// by `1.65 * junction_edt_radius` for thick solid walls).
    pub min_spur_length_px: f64,
    /// Sliding chord half-window (in pixels) for sharp corner splitting along degree-2 chains.
    pub corner_window_px: usize,
    /// Corner turning-angle threshold in degrees (splits `leaf -> swing arc` 90-deg tips and L-corners).
    pub corner_split_angle_deg: f64,
    /// Douglas-Peucker polyline simplification tolerance in pixels.
    pub douglas_peucker_epsilon_px: f64,
    /// Minimum chain chord deviation (sagitta) in pixels to consider fitting a circular arc.
    pub min_arc_sagitta_px: f64,
    /// Maximum allowed Pratt circle radial RMS residual in pixels.
    pub max_arc_rms_error_px: f64,
    /// Minimum and maximum circular arc radius in pixels.
    pub min_arc_radius_px: f64,
    pub max_arc_radius_px: f64,
    /// Orthogonal / axis snap tolerance in degrees (`0.0` disables axis snapping).
    pub ortho_snap_tolerance_deg: f64,
    /// Minimum fitted line segment length in pixels.
    pub min_segment_length_px: f64,
}

impl Default for VectorizeConfig {
    fn default() -> Self {
        Self {
            thinning: ThinningMethod::ZhangSuen,
            min_spur_length_px: 5.0,
            corner_window_px: 6,
            corner_split_angle_deg: 42.0,
            douglas_peucker_epsilon_px: 1.75,
            min_arc_sagitta_px: 2.3,
            max_arc_rms_error_px: 1.45,
            min_arc_radius_px: 8.0,
            max_arc_radius_px: 800.0,
            ortho_snap_tolerance_deg: 0.22,
            min_segment_length_px: 3.0,
        }
    }
}

impl VectorizeConfig {
    /// Returns a `VectorizeConfig` whose pixel tolerances are scaled relative to the
    /// `50 px/m` reference baseline while keeping `ortho_snap_tolerance_deg` at `0.22°`.
    pub fn for_scale(scale: f64) -> Self {
        let s = scale.clamp(0.25, 8.0);
        let d = Self::default();
        Self {
            thinning: d.thinning,
            min_spur_length_px: (d.min_spur_length_px * s).max(2.0),
            corner_window_px: ((d.corner_window_px as f64) * s).round().clamp(4.0, 24.0) as usize,
            corner_split_angle_deg: d.corner_split_angle_deg,
            douglas_peucker_epsilon_px: (d.douglas_peucker_epsilon_px * s).clamp(0.75, 10.0),
            min_arc_sagitta_px: (d.min_arc_sagitta_px * s).max(1.2),
            max_arc_rms_error_px: (d.max_arc_rms_error_px * s).clamp(0.9, 6.0),
            min_arc_radius_px: (d.min_arc_radius_px * s).max(4.0),
            max_arc_radius_px: d.max_arc_radius_px * s,
            ortho_snap_tolerance_deg: d.ortho_snap_tolerance_deg,
            min_segment_length_px: (d.min_segment_length_px * s).max(2.0),
        }
    }
}

/// Fitted straight vector segment with distance-transform & perpendicular chord thickness metrics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VectorSegment {
    pub id: usize,
    pub start: Point2,
    pub end: Point2,
    /// Median local stroke thickness in pixels measured across interior points.
    pub thickness_px: f64,
    /// Maximum EDT ridge thickness along this segment.
    pub max_thickness_px: f64,
    pub start_is_junction: bool,
    pub end_is_junction: bool,
}

impl VectorSegment {
    #[inline]
    pub fn length(&self) -> f64 {
        self.start.dist(self.end)
    }

    #[inline]
    pub fn angle_rad(&self) -> f64 {
        (self.end.y - self.start.y).atan2(self.end.x - self.start.x)
    }

    #[inline]
    pub fn dir_unit(&self) -> Point2 {
        let len = self.length();
        if len < 1e-9 {
            Point2::new(1.0, 0.0)
        } else {
            Point2::new(
                (self.end.x - self.start.x) / len,
                (self.end.y - self.start.y) / len,
            )
        }
    }

    #[inline]
    pub fn midpoint(&self) -> Point2 {
        self.start.midpoint(self.end)
    }
}

/// Fitted circular arc primitive with RMS radial residual and stroke thickness.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VectorArc {
    pub id: usize,
    pub arc: ArcGeom,
    pub start_pt: Point2,
    pub end_pt: Point2,
    pub rms_error_px: f64,
    pub thickness_px: f64,
}

/// Fitted circle parameters `(center, radius, rms_radial_error)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CircleFit {
    pub center: Point2,
    pub radius: f64,
    pub rms_error: f64,
}

/// Exact 2D Euclidean distance field (`dist` = distance in pixels to nearest `0` background pixel).
#[derive(Debug, Clone)]
pub struct DistanceField {
    pub width: u32,
    pub height: u32,
    pub dist: Vec<f32>,
}

impl DistanceField {
    #[inline]
    pub fn get(&self, x: i32, y: i32) -> f32 {
        if x < 0 || y < 0 || x >= self.width as i32 || y >= self.height as i32 {
            0.0
        } else {
            self.dist[(y as usize) * (self.width as usize) + (x as usize)]
        }
    }

    /// Samples maximum EDT value in the 3x3 neighborhood around `(x, y)` so off-center
    /// even-width ridges report true half-width.
    #[inline]
    pub fn local_ridge_radius(&self, x: i32, y: i32) -> f32 {
        let mut best = 0.0f32;
        for dy in -1..=1 {
            for dx in -1..=1 {
                best = best.max(self.get(x + dx, y + dy));
            }
        }
        best
    }
}

/// Output of the skeletonization and vectorization pipeline.
#[derive(Debug, Clone)]
pub struct VectorizeOutput {
    pub skeleton: BinaryMask,
    pub distance_field: DistanceField,
    pub segments: Vec<VectorSegment>,
    pub arcs: Vec<VectorArc>,
    pub metrics: VectorizeMetrics,
}

// ============================================================================
// 1. Exact O(W*H) 2D Euclidean Distance Transform (Felzenszwalb & Huttenlocher)
// ============================================================================

fn edt_1d_padded(f: &[f64], n: usize, out: &mut [f64], v: &mut [usize], z: &mut [f64]) {
    // Padded array of size `m = n + 2` where indices `0` and `n + 1` represent out-of-image
    // background pixels with value `0.0`, while `1..=n` hold `f[0..n]`.
    let m = n + 2;
    let val_at = |idx: usize| -> f64 {
        if idx == 0 || idx == n + 1 {
            0.0
        } else {
            f[idx - 1]
        }
    };

    let mut k = 0usize;
    v[0] = 0;
    z[0] = f64::NEG_INFINITY;
    z[1] = f64::INFINITY;

    for q in 1..m {
        let fq = val_at(q);
        let qf = q as f64;
        let mut s;
        loop {
            let vk = v[k];
            let vkf = vk as f64;
            let fvk = val_at(vk);
            s = ((fq + qf * qf) - (fvk + vkf * vkf)) / (2.0 * (qf - vkf));
            if s > z[k] {
                break;
            }
            if k == 0 {
                break;
            }
            k -= 1;
        }
        k += 1;
        v[k] = q;
        z[k] = s;
        z[k + 1] = f64::INFINITY;
    }

    let mut k = 0usize;
    for (i, out_val) in out.iter_mut().enumerate().take(n) {
        let q = (i + 1) as f64;
        while z[k + 1] < q {
            k += 1;
        }
        let vk = v[k];
        let diff = q - (vk as f64);
        *out_val = diff * diff + val_at(vk);
    }
}

/// Computes the exact 2D Euclidean Distance Transform of foreground (`1`) pixels to the nearest
/// background (`0` or outside-border) pixel in strict `O(W * H)` time.
pub fn euclidean_distance_transform(mask: &BinaryMask) -> DistanceField {
    let w = mask.width as usize;
    let h = mask.height as usize;
    let inf = ((w + h) * (w + h) * 4) as f64;

    let mut grid = vec![0.0f64; w * h];
    for i in 0..w * h {
        grid[i] = if mask.data[i] != 0 { inf } else { 0.0 };
    }

    let max_dim = w.max(h);
    let mut col_in = vec![0.0f64; h];
    let mut col_out = vec![0.0f64; h];
    let mut row_in = vec![0.0f64; w];
    let mut row_out = vec![0.0f64; w];
    let mut v = vec![0usize; max_dim + 3];
    let mut z = vec![0.0f64; max_dim + 4];

    // Pass 1: 1D squared EDT along columns.
    for x in 0..w {
        for y in 0..h {
            col_in[y] = grid[y * w + x];
        }
        edt_1d_padded(&col_in, h, &mut col_out, &mut v, &mut z);
        for y in 0..h {
            grid[y * w + x] = col_out[y];
        }
    }

    // Pass 2: 1D squared EDT along rows + square root.
    let mut dist = vec![0.0f32; w * h];
    for y in 0..h {
        let row_off = y * w;
        row_in.copy_from_slice(&grid[row_off..row_off + w]);
        edt_1d_padded(&row_in, w, &mut row_out, &mut v, &mut z);
        for x in 0..w {
            dist[row_off + x] = row_out[x].sqrt() as f32;
        }
    }

    DistanceField {
        width: mask.width,
        height: mask.height,
        dist,
    }
}

// ============================================================================
// 2. Topological 1-Pixel Thinning (Zhang-Suen & Guo-Hall + Staircase Removal)
// ============================================================================

#[inline]
fn neighbors_clockwise(data: &[u8], w: usize, x: usize, y: usize) -> [u8; 8] {
    let p2 = data[(y - 1) * w + x];
    let p3 = data[(y - 1) * w + x + 1];
    let p4 = data[y * w + x + 1];
    let p5 = data[(y + 1) * w + x + 1];
    let p6 = data[(y + 1) * w + x];
    let p7 = data[(y + 1) * w + x - 1];
    let p8 = data[y * w + x - 1];
    let p9 = data[(y - 1) * w + x - 1];
    [p2, p3, p4, p5, p6, p7, p8, p9]
}

#[inline]
fn crossing_number_8(n: &[u8; 8]) -> u8 {
    let [p2, p3, p4, p5, p6, p7, p8, p9] = *n;
    ((1 - p2) & (p3 | p4))
        + ((1 - p4) & (p5 | p6))
        + ((1 - p6) & (p7 | p8))
        + ((1 - p8) & (p9 | p2))
}

/// Performs 1-pixel topological thinning preserving endpoints, branches, and loops.
pub fn skeletonize(mask: &BinaryMask, method: ThinningMethod) -> BinaryMask {
    // Pad by 1 background pixel around all borders so inner loop never checks bounds.
    let orig_w = mask.width as usize;
    let orig_h = mask.height as usize;
    let w = orig_w + 2;
    let h = orig_h + 2;
    let mut data = vec![0u8; w * h];
    for y in 0..orig_h {
        for x in 0..orig_w {
            data[(y + 1) * w + (x + 1)] = u8::from(mask.data[y * orig_w + x] != 0);
        }
    }

    let mut to_clear = Vec::with_capacity(2048);

    match method {
        ThinningMethod::ZhangSuen => loop {
            let mut changed = false;
            for sub in 0..2 {
                to_clear.clear();
                for y in 1..h - 1 {
                    let row = y * w;
                    for x in 1..w - 1 {
                        if data[row + x] == 0 {
                            continue;
                        }
                        let [p2, p3, p4, p5, p6, p7, p8, p9] = neighbors_clockwise(&data, w, x, y);
                        let b = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9;
                        if !(2..=6).contains(&b) {
                            continue;
                        }
                        let a = u8::from(p2 == 0 && p3 == 1)
                            + u8::from(p3 == 0 && p4 == 1)
                            + u8::from(p4 == 0 && p5 == 1)
                            + u8::from(p5 == 0 && p6 == 1)
                            + u8::from(p6 == 0 && p7 == 1)
                            + u8::from(p7 == 0 && p8 == 1)
                            + u8::from(p8 == 0 && p9 == 1)
                            + u8::from(p9 == 0 && p2 == 1);
                        if a != 1 {
                            continue;
                        }
                        let cond = if sub == 0 {
                            (p2 & p4 & p6) == 0 && (p4 & p6 & p8) == 0
                        } else {
                            (p2 & p4 & p8) == 0 && (p2 & p6 & p8) == 0
                        };
                        if cond {
                            to_clear.push(row + x);
                        }
                    }
                }
                if !to_clear.is_empty() {
                    changed = true;
                    for &idx in &to_clear {
                        data[idx] = 0;
                    }
                }
            }
            if !changed {
                break;
            }
        },
        ThinningMethod::GuoHall => loop {
            let mut changed = false;
            for sub in 0..2 {
                to_clear.clear();
                for y in 1..h - 1 {
                    let row = y * w;
                    for x in 1..w - 1 {
                        if data[row + x] == 0 {
                            continue;
                        }
                        let n = neighbors_clockwise(&data, w, x, y);
                        if crossing_number_8(&n) != 1 {
                            continue;
                        }
                        let [p2, p3, p4, p5, p6, p7, p8, p9] = n;
                        let n1 = (p9 | p2) + (p3 | p4) + (p5 | p6) + (p7 | p8);
                        let n2 = (p2 | p3) + (p4 | p5) + (p6 | p7) + (p8 | p9);
                        let nm = n1.min(n2);
                        if !(2..=3).contains(&nm) {
                            continue;
                        }
                        let cond = if sub == 0 {
                            ((p2 | p3 | (1 - p5)) & p4) == 0
                        } else {
                            ((p6 | p7 | (1 - p9)) & p8) == 0
                        };
                        if cond {
                            to_clear.push(row + x);
                        }
                    }
                }
                if !to_clear.is_empty() {
                    changed = true;
                    for &idx in &to_clear {
                        data[idx] = 0;
                    }
                }
            }
            if !changed {
                break;
            }
        },
    }

    // Sequential m-connectivity L-staircase pruning: removes redundant 90-degree 3-pixel elbows
    // ONLY when 8-crossing number == 1, strictly preserving 8-connectivity and endpoints while
    // ensuring curve interior pixels have exact 8-degree == 2.
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let idx = y * w + x;
            if data[idx] == 0 {
                continue;
            }
            let n = neighbors_clockwise(&data, w, x, y);
            let sum: u8 = n.iter().sum();
            if sum < 2 || crossing_number_8(&n) != 1 {
                continue;
            }
            let [p2, p3, p4, p5, p6, p7, p8, p9] = n;
            let is_staircase = (p2 == 1 && p4 == 1 && p7 == 0)
                || (p4 == 1 && p6 == 1 && p9 == 0)
                || (p6 == 1 && p8 == 1 && p3 == 0)
                || (p8 == 1 && p2 == 1 && p5 == 0);
            if is_staircase {
                data[idx] = 0;
            }
        }
    }

    let mut out = BinaryMask::new_zero(mask.width, mask.height);
    for y in 0..orig_h {
        for x in 0..orig_w {
            out.data[y * orig_w + x] = data[(y + 1) * w + (x + 1)];
        }
    }
    out
}

// ============================================================================
// 3. Skeleton Junction Graph Extraction & Blunt-Cap Spur Pruning
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NodeKind {
    Endpoint,
    Junction,
}

#[derive(Debug, Clone)]
struct GraphNode {
    kind: NodeKind,
    pos: Point2,
    edt_radius: f32,
    alive: bool,
}

#[derive(Debug, Clone)]
struct PixelChain {
    start_node: usize,
    end_node: usize,
    /// Ordered points from `start_node` to `end_node` inclusive.
    points: Vec<Point2>,
    alive: bool,
}

impl PixelChain {
    fn arc_length(&self) -> f64 {
        let mut s = 0.0;
        for pair in self.points.windows(2) {
            s += pair[0].dist(pair[1]);
        }
        s
    }
}

const NEIGH8: [(i32, i32); 8] = [
    (0, -1),
    (1, -1),
    (1, 0),
    (1, 1),
    (0, 1),
    (-1, 1),
    (-1, 0),
    (-1, -1),
];

fn extract_and_prune_chains(
    skel: &BinaryMask,
    edt: &DistanceField,
    min_spur_length_px: f64,
) -> (Vec<PixelChain>, usize, usize, usize, usize, usize) {
    let w = skel.width as usize;
    let h = skel.height as usize;

    let mut deg = vec![0u8; w * h];
    let mut skel_pixels = 0usize;
    for y in 0..h {
        for x in 0..w {
            if skel.data[y * w + x] == 0 {
                continue;
            }
            skel_pixels += 1;
            let mut d = 0u8;
            for &(dx, dy) in &NEIGH8 {
                if skel.get(x as i32 + dx, y as i32 + dy) != 0 {
                    d += 1;
                }
            }
            deg[y * w + x] = d;
        }
    }

    // Assign node IDs to clusters of degree >= 3 pixels (Junctions) and isolated degree == 1 pixels (Endpoints).
    let mut pixel_node: Vec<Option<usize>> = vec![None; w * h];
    let mut nodes: Vec<GraphNode> = Vec::new();

    // Cluster adjacent degree >= 3 junction pixels.
    let mut queue = VecDeque::new();
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            if skel.data[idx] == 0 || deg[idx] < 3 || pixel_node[idx].is_some() {
                continue;
            }
            let node_id = nodes.len();
            pixel_node[idx] = Some(node_id);
            queue.push_back((x, y));
            let mut sx = 0.0;
            let mut sy = 0.0;
            let mut cnt = 0usize;
            let mut max_edt = 0.0f32;

            while let Some((cx, cy)) = queue.pop_front() {
                sx += cx as f64;
                sy += cy as f64;
                cnt += 1;
                // Sample EDT in 5x5 neighborhood around junction so thick-wall ridges are captured accurately.
                for dy in -2..=2 {
                    for dx in -2..=2 {
                        max_edt = max_edt.max(edt.get(cx as i32 + dx, cy as i32 + dy));
                    }
                }
                for &(dx, dy) in &NEIGH8 {
                    let nx = cx as i32 + dx;
                    let ny = cy as i32 + dy;
                    if nx >= 0 && ny >= 0 && (nx as usize) < w && (ny as usize) < h {
                        let nidx = (ny as usize) * w + (nx as usize);
                        if skel.data[nidx] != 0 && deg[nidx] >= 3 && pixel_node[nidx].is_none() {
                            pixel_node[nidx] = Some(node_id);
                            queue.push_back((nx as usize, ny as usize));
                        }
                    }
                }
            }

            nodes.push(GraphNode {
                kind: NodeKind::Junction,
                pos: Point2::new(sx / (cnt as f64), sy / (cnt as f64)),
                edt_radius: max_edt,
                alive: true,
            });
        }
    }

    let junction_count = nodes.len();

    // Create Endpoint nodes for degree <= 1 pixels.
    let mut endpoint_count = 0usize;
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            if skel.data[idx] == 0 || deg[idx] > 1 || pixel_node[idx].is_some() {
                continue;
            }
            if deg[idx] == 0 {
                continue;
            }
            let node_id = nodes.len();
            pixel_node[idx] = Some(node_id);
            endpoint_count += 1;
            nodes.push(GraphNode {
                kind: NodeKind::Endpoint,
                pos: Point2::new(x as f64, y as f64),
                edt_radius: edt.local_ridge_radius(x as i32, y as i32),
                alive: true,
            });
        }
    }

    // Trace every chain between nodes.
    let mut visited_deg2 = vec![false; w * h];
    let mut visited_direct_edges: HashSet<(usize, usize)> = HashSet::new();
    let mut chains: Vec<PixelChain> = Vec::new();

    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            let Some(start_node) = pixel_node[idx] else {
                continue;
            };

            for &(dx, dy) in &NEIGH8 {
                let nx = x as i32 + dx;
                let ny = y as i32 + dy;
                if nx < 0 || ny < 0 || (nx as usize) >= w || (ny as usize) >= h {
                    continue;
                }
                let nidx = (ny as usize) * w + (nx as usize);
                if skel.data[nidx] == 0 {
                    continue;
                }

                if let Some(other_node) = pixel_node[nidx] {
                    if other_node != start_node {
                        let key = if idx < nidx { (idx, nidx) } else { (nidx, idx) };
                        if visited_direct_edges.insert(key) {
                            chains.push(PixelChain {
                                start_node,
                                end_node: other_node,
                                points: vec![nodes[start_node].pos, nodes[other_node].pos],
                                alive: true,
                            });
                        }
                    }
                    continue;
                }

                // `nidx` is an unvisited degree-2 interior curve pixel.
                if visited_deg2[nidx] {
                    continue;
                }

                let mut pts = Vec::with_capacity(64);
                pts.push(nodes[start_node].pos);

                let mut prev_idx = idx;
                let mut cur_x = nx as usize;
                let mut cur_y = ny as usize;
                let end_node = loop {
                    let cur_idx = cur_y * w + cur_x;
                    visited_deg2[cur_idx] = true;
                    pts.push(Point2::new(cur_x as f64, cur_y as f64));

                    // Look for next neighbor (preferring unvisited degree-2, or terminal node != prev_idx).
                    let mut next_deg2 = None;
                    let mut next_terminal = None;
                    for &(sdx, sdy) in &NEIGH8 {
                        let tx = cur_x as i32 + sdx;
                        let ty = cur_y as i32 + sdy;
                        if tx < 0 || ty < 0 || (tx as usize) >= w || (ty as usize) >= h {
                            continue;
                        }
                        let tidx = (ty as usize) * w + (tx as usize);
                        if skel.data[tidx] == 0 || tidx == prev_idx {
                            continue;
                        }
                        if let Some(nid) = pixel_node[tidx] {
                            next_terminal = Some(nid);
                        } else if !visited_deg2[tidx] {
                            next_deg2 = Some((tx as usize, ty as usize));
                        }
                    }

                    if let Some((nx2, ny2)) = next_deg2 {
                        prev_idx = cur_idx;
                        cur_x = nx2;
                        cur_y = ny2;
                    } else if let Some(end_nid) = next_terminal {
                        pts.push(nodes[end_nid].pos);
                        break end_nid;
                    } else {
                        // Fallback dead end
                        let nid = nodes.len();
                        nodes.push(GraphNode {
                            kind: NodeKind::Endpoint,
                            pos: Point2::new(cur_x as f64, cur_y as f64),
                            edt_radius: edt.local_ridge_radius(cur_x as i32, cur_y as i32),
                            alive: true,
                        });
                        break nid;
                    }
                };

                chains.push(PixelChain {
                    start_node,
                    end_node,
                    points: pts,
                    alive: true,
                });
            }
        }
    }

    // Also capture pure closed loops (e.g. freestanding circles with zero degree!=2 pixels).
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            if skel.data[idx] == 0 || pixel_node[idx].is_some() || visited_deg2[idx] {
                continue;
            }
            let nid = nodes.len();
            let start_pos = Point2::new(x as f64, y as f64);
            nodes.push(GraphNode {
                kind: NodeKind::Junction,
                pos: start_pos,
                edt_radius: edt.local_ridge_radius(x as i32, y as i32),
                alive: true,
            });
            let mut pts = vec![start_pos];
            visited_deg2[idx] = true;
            let mut cur_x = x;
            let mut cur_y = y;

            loop {
                let mut next_step = None;
                for &(dx, dy) in &NEIGH8 {
                    let nx = cur_x as i32 + dx;
                    let ny = cur_y as i32 + dy;
                    if nx < 0 || ny < 0 || (nx as usize) >= w || (ny as usize) >= h {
                        continue;
                    }
                    let nidx = (ny as usize) * w + (nx as usize);
                    if skel.data[nidx] != 0 && pixel_node[nidx].is_none() && !visited_deg2[nidx] {
                        next_step = Some((nx as usize, ny as usize, nidx));
                        break;
                    }
                }
                if let Some((nx, ny, nidx)) = next_step {
                    visited_deg2[nidx] = true;
                    pts.push(Point2::new(nx as f64, ny as f64));
                    cur_x = nx;
                    cur_y = ny;
                } else {
                    break;
                }
            }
            if pts.len() >= 6 {
                pts.push(start_pos);
                chains.push(PixelChain {
                    start_node: nid,
                    end_node: nid,
                    points: pts,
                    alive: true,
                });
            }
        }
    }

    let raw_chains = chains.len();
    let mut pruned_spurs = 0usize;

    // Iteratively prune short medial-axis corner spurs ("fishtails") at blunt ends of thick bars,
    // and collapse degree-2 former-junction nodes into continuous chains.
    for _pass in 0..3 {
        let mut incident: Vec<Vec<usize>> = vec![Vec::new(); nodes.len()];
        for (cid, ch) in chains.iter().enumerate() {
            if !ch.alive {
                continue;
            }
            incident[ch.start_node].push(cid);
            if ch.end_node != ch.start_node {
                incident[ch.end_node].push(cid);
            }
        }

        let mut pruned_this_pass = 0usize;
        for (cid, chain) in chains.iter_mut().enumerate() {
            if !chain.alive {
                continue;
            }
            let s = chain.start_node;
            let e = chain.end_node;
            if s == e {
                continue;
            }
            let s_deg = incident[s].len();
            let e_deg = incident[e].len();

            let (leaf_node, junc_node) = if s_deg == 1 && e_deg >= 3 {
                (s, e)
            } else if e_deg == 1 && s_deg >= 3 {
                (e, s)
            } else {
                continue;
            };

            if incident[junc_node].len() < 2 {
                continue;
            }

            let max_spur = min_spur_length_px.max(1.75 * (nodes[junc_node].edt_radius as f64));
            let len = chain.arc_length();
            if len <= max_spur {
                chain.alive = false;
                nodes[leaf_node].alive = false;
                incident[junc_node].retain(|&x| x != cid);
                incident[leaf_node].clear();
                pruned_spurs += 1;
                pruned_this_pass += 1;
            }
        }

        // Collapse any junction node whose remaining live incident count is now 2.
        for nid in 0..nodes.len() {
            if !nodes[nid].alive || incident[nid].len() != 2 {
                continue;
            }
            let c1 = incident[nid][0];
            let c2 = incident[nid][1];
            if c1 == c2 || !chains[c1].alive || !chains[c2].alive {
                continue;
            }
            // Orient c1 so it ends at `nid`, and c2 so it starts at `nid`.
            let (mut pts1, other1) = if chains[c1].end_node == nid {
                (chains[c1].points.clone(), chains[c1].start_node)
            } else {
                let mut p = chains[c1].points.clone();
                p.reverse();
                (p, chains[c1].end_node)
            };
            let (pts2, other2) = if chains[c2].start_node == nid {
                (chains[c2].points.clone(), chains[c2].end_node)
            } else {
                let mut p = chains[c2].points.clone();
                p.reverse();
                (p, chains[c2].start_node)
            };

            if !pts2.is_empty() {
                pts1.extend_from_slice(&pts2[1..]);
            }
            chains[c1].start_node = other1;
            chains[c1].end_node = other2;
            chains[c1].points = pts1;
            chains[c2].alive = false;
            nodes[nid].alive = false;

            if other1 != other2 {
                for slot in &mut incident[other2] {
                    if *slot == c2 {
                        *slot = c1;
                    }
                }
            }
            incident[nid].clear();
        }

        if pruned_this_pass == 0 {
            break;
        }
    }

    // Recompute live degrees so remaining true junctions vs free endpoints are accurately tagged.
    let mut final_deg = vec![0usize; nodes.len()];
    for ch in &chains {
        if ch.alive {
            final_deg[ch.start_node] += 1;
            final_deg[ch.end_node] += 1;
        }
    }
    for (nid, node) in nodes.iter_mut().enumerate() {
        if node.alive {
            node.kind = if final_deg[nid] >= 2 {
                NodeKind::Junction
            } else {
                NodeKind::Endpoint
            };
        }
    }

    let live_chains: Vec<PixelChain> = chains.into_iter().filter(|c| c.alive).collect();
    (
        live_chains,
        skel_pixels,
        junction_count,
        endpoint_count,
        raw_chains,
        pruned_spurs,
    )
}

// ============================================================================
// 4. Corner Splitting, Douglas-Peucker, and Kåsa / Pratt Circle/Arc Fitting
// ============================================================================

/// Splits a pixel chain where local EDT stroke thickness transitions between a thick solid
/// ridge (`2*r - 1 >= 5.0` px) and a thin drafting stroke (`2*r - 1 < 4.4` px), trimming
/// the short diagonal cap-transition pixels inside the thick bar's end ball so thick walls
/// never stay fused to thin door swing arcs or window glazing lines.
fn split_chain_at_thickness_transitions(pts: &[Point2], edt: &DistanceField) -> Vec<Vec<Point2>> {
    if pts.len() < 8 {
        return vec![pts.to_vec()];
    }
    let is_thick: Vec<bool> = pts
        .iter()
        .map(|p| {
            let r = edt.local_ridge_radius(p.x.round() as i32, p.y.round() as i32) as f64;
            (2.0 * r - 1.0) >= 5.0
        })
        .collect();

    // Smooth isolated 1-2 pixel flicker along noisy ridges using a 5-tap majority window.
    let n = pts.len();
    let mut smooth = is_thick.clone();
    for (i, slot) in smooth.iter_mut().enumerate().take(n) {
        let lo = i.saturating_sub(2);
        let hi = (i + 2).min(n - 1);
        let mut trues = 0usize;
        for &flag in &is_thick[lo..=hi] {
            if flag {
                trues += 1;
            }
        }
        *slot = trues * 2 > (hi - lo + 1);
    }

    let mut runs: Vec<(usize, usize, bool)> = Vec::new();
    let mut run_start = 0usize;
    for i in 1..n {
        if smooth[i] != smooth[run_start] {
            runs.push((run_start, i - 1, smooth[run_start]));
            run_start = i;
        }
    }
    runs.push((run_start, n - 1, smooth[run_start]));

    if runs.len() <= 1 {
        return vec![pts.to_vec()];
    }

    let num_runs = runs.len();
    let mut out = Vec::with_capacity(num_runs);
    for (ri, &(mut s, mut e, thick)) in runs.iter().enumerate() {
        if thick {
            // Trim cap-corner bend pixels at transitions adjacent to thin runs (~0.75 * radius).
            if ri > 0 {
                let r = edt.local_ridge_radius(pts[s].x.round() as i32, pts[s].y.round() as i32)
                    as usize;
                s = (s + r.clamp(2, 9)).min(e);
            }
            if ri + 1 < num_runs {
                let r = edt.local_ridge_radius(pts[e].x.round() as i32, pts[e].y.round() as i32)
                    as usize;
                e = e.saturating_sub(r.clamp(2, 9)).max(s);
            }
        }
        if e > s + 1 {
            out.push(pts[s..=e].to_vec());
        }
    }

    if out.is_empty() {
        vec![pts.to_vec()]
    } else {
        out
    }
}

/// Splits a pixel chain at sharp tangent discontinuities (e.g., 90-degree transition
/// between a straight door leaf and its quarter-circle swing arc, or an L-wall elbow).
pub fn split_chain_at_sharp_corners(
    pts: &[Point2],
    window: usize,
    split_angle_deg: f64,
) -> Vec<Vec<Point2>> {
    let w = window.max(3);
    if pts.len() < 2 * w + 3 {
        return vec![pts.to_vec()];
    }

    let thresh_rad = split_angle_deg.to_radians();
    let n = pts.len();
    let mut turn_angles = vec![0.0f64; n];

    for i in w..(n - w) {
        let p_prev = pts[i - w];
        let p_cur = pts[i];
        let p_next = pts[i + w];
        let v1x = p_cur.x - p_prev.x;
        let v1y = p_cur.y - p_prev.y;
        let v2x = p_next.x - p_cur.x;
        let v2y = p_next.y - p_cur.y;
        let l1 = (v1x * v1x + v1y * v1y).sqrt();
        let l2 = (v2x * v2x + v2y * v2y).sqrt();
        if l1 < 1e-6 || l2 < 1e-6 {
            continue;
        }
        let cos_t = ((v1x * v2x + v1y * v2y) / (l1 * l2)).clamp(-1.0, 1.0);
        turn_angles[i] = cos_t.acos();
    }

    // Extract non-maximum-suppressed local peaks above threshold.
    let mut splits = Vec::new();
    let mut i = w;
    while i < n - w {
        let a = turn_angles[i];
        if a >= thresh_rad {
            let mut best_idx = i;
            let mut best_val = a;
            let end_search = (i + w).min(n - w - 1);
            for (j, &val) in turn_angles
                .iter()
                .enumerate()
                .take(end_search + 1)
                .skip(i + 1)
            {
                if val > best_val {
                    best_val = val;
                    best_idx = j;
                }
            }
            splits.push(best_idx);
            i = best_idx + w;
        } else {
            i += 1;
        }
    }

    if splits.is_empty() {
        return vec![pts.to_vec()];
    }

    let mut subchains = Vec::with_capacity(splits.len() + 1);
    let mut start = 0usize;
    for sp in splits {
        if sp > start {
            subchains.push(pts[start..=sp].to_vec());
        }
        start = sp;
    }
    if start + 1 < n {
        subchains.push(pts[start..].to_vec());
    }
    subchains
}

#[inline]
fn point_segment_distance(p: Point2, a: Point2, b: Point2) -> f64 {
    let dx = b.x - a.x;
    let dy = b.y - a.y;
    let len2 = dx * dx + dy * dy;
    if len2 < 1e-12 {
        return p.dist(a);
    }
    let t = (((p.x - a.x) * dx + (p.y - a.y) * dy) / len2).clamp(0.0, 1.0);
    let proj = Point2::new(a.x + t * dx, a.y + t * dy);
    p.dist(proj)
}

/// Ramer-Douglas-Peucker recursive polyline simplification.
pub fn douglas_peucker(pts: &[Point2], epsilon: f64) -> Vec<Point2> {
    if pts.len() <= 2 {
        return pts.to_vec();
    }
    let first = pts[0];
    let last = pts[pts.len() - 1];

    let mut max_dist = 0.0f64;
    let mut max_idx = 0usize;
    for (i, &p) in pts.iter().enumerate().take(pts.len() - 1).skip(1) {
        let d = point_segment_distance(p, first, last);
        if d > max_dist {
            max_dist = d;
            max_idx = i;
        }
    }

    if max_dist > epsilon && max_idx > 0 {
        let mut left = douglas_peucker(&pts[..=max_idx], epsilon);
        let right = douglas_peucker(&pts[max_idx..], epsilon);
        left.pop();
        left.extend(right);
        left
    } else {
        vec![first, last]
    }
}

/// Kåsa algebraic least-squares circle fit.
pub fn fit_circle_kasa(pts: &[Point2]) -> Option<CircleFit> {
    if pts.len() < 3 {
        return None;
    }
    let n = pts.len() as f64;
    let mx = pts.iter().map(|p| p.x).sum::<f64>() / n;
    let my = pts.iter().map(|p| p.y).sum::<f64>() / n;

    let mut suu = 0.0;
    let mut svv = 0.0;
    let mut suv = 0.0;
    let mut suz = 0.0;
    let mut svz = 0.0;
    for p in pts {
        let u = p.x - mx;
        let v = p.y - my;
        let z = u * u + v * v;
        suu += u * u;
        svv += v * v;
        suv += u * v;
        suz += u * z;
        svz += v * z;
    }

    let det = suu * svv - suv * suv;
    if det.abs() < 1e-9 {
        return None;
    }
    let a = 0.5 * (suz * svv - svz * suv) / det;
    let b = 0.5 * (suu * svz - suv * suz) / det;
    let r2 = a * a + b * b + (suu + svv) / n;
    if !r2.is_finite() || r2 <= 0.0 {
        return None;
    }
    let center = Point2::new(mx + a, my + b);
    let radius = r2.sqrt();
    let rms_error = radial_rms_error(pts, center, radius);
    Some(CircleFit {
        center,
        radius,
        rms_error,
    })
}

/// Pratt gradient-weighted algebraic circle fit followed by Gauss-Newton geometric
/// radial residual refinement. Eliminates Kåsa's small-radius bias on 90-degree door arcs.
pub fn fit_circle_pratt(pts: &[Point2]) -> Option<CircleFit> {
    if pts.len() < 4 {
        return fit_circle_kasa(pts);
    }
    let n = pts.len() as f64;
    let mx = pts.iter().map(|p| p.x).sum::<f64>() / n;
    let my = pts.iter().map(|p| p.y).sum::<f64>() / n;

    let mut mxx = 0.0;
    let mut myy = 0.0;
    let mut mxy = 0.0;
    let mut mxz = 0.0;
    let mut myz = 0.0;
    let mut mzz = 0.0;

    for p in pts {
        let u = p.x - mx;
        let v = p.y - my;
        let z = u * u + v * v;
        mxx += u * u;
        myy += v * v;
        mxy += u * v;
        mxz += u * z;
        myz += v * z;
        mzz += z * z;
    }
    mxx /= n;
    myy /= n;
    mxy /= n;
    mxz /= n;
    myz /= n;
    mzz /= n;

    let mz = mxx + myy;
    let cov_xy = mxx * myy - mxy * mxy;
    let var_z = mzz - mz * mz;

    let a2 = 4.0 * cov_xy - 3.0 * mz * mz - mzz;
    let a1 = var_z * mz + 4.0 * cov_xy * mz - mxz * mxz - myz * myz;
    let a0 = mxz * (mxz * myy - myz * mxy) + myz * (myz * mxx - mxz * mxy) - var_z * cov_xy;
    let a22 = a2 + a2;

    // Solve depressed quartic `Q(eta) = a0 + eta * (a1 + eta * (a2 + 4 * eta^2)) = 0`
    // for the smallest non-negative root via Newton-Raphson starting at `eta = 0`.
    let mut eta = 0.0f64;
    let mut y = a0;
    for _ in 0..20 {
        let dy = a1 + eta * (a22 + 16.0 * eta * eta);
        if dy.abs() < 1e-12 {
            break;
        }
        let next = (eta - y / dy).max(0.0);
        let next_y = a0 + next * (a1 + next * (a2 + 4.0 * next * next));
        if (next - eta).abs() < 1e-11 || next_y.abs() >= y.abs() && next_y.abs() < 1e-9 {
            eta = next;
            break;
        }
        eta = next;
        y = next_y;
    }

    let d11 = mxx - eta;
    let d22 = myy - eta;
    let det = d11 * d22 - mxy * mxy;
    if det.abs() < 1e-9 {
        return fit_circle_kasa(pts);
    }

    // Solve [d11, mxy; mxy, d22] * [beta; gamma] = -[mxz; myz], center = (-beta/2, -gamma/2).
    let a = 0.5 * (mxz * d22 - myz * mxy) / det;
    let b = 0.5 * (d11 * myz - mxy * mxz) / det;
    let r2 = a * a + b * b + mz + 2.0 * eta;
    if !r2.is_finite() || r2 <= 0.0 {
        return fit_circle_kasa(pts);
    }

    let mut cx = mx + a;
    let mut cy = my + b;
    let mut r = r2.sqrt();

    // 3 Gauss-Newton geometric radial distance refinement iterations.
    for _ in 0..3 {
        let mut j11 = 0.0;
        let mut j12 = 0.0;
        let mut j13 = 0.0;
        let mut j22 = 0.0;
        let mut j23 = 0.0;
        let mut b1 = 0.0;
        let mut b2 = 0.0;
        let mut b3 = 0.0;
        let mut valid = 0usize;

        for p in pts {
            let dx = cx - p.x;
            let dy = cy - p.y;
            let d = (dx * dx + dy * dy).sqrt();
            if d < 1e-6 {
                continue;
            }
            let ux = dx / d;
            let uy = dy / d;
            let res = d - r;
            j11 += ux * ux;
            j12 += ux * uy;
            j13 -= ux;
            j22 += uy * uy;
            j23 -= uy;
            b1 -= ux * res;
            b2 -= uy * res;
            b3 += res;
            valid += 1;
        }
        if valid < 4 {
            break;
        }
        let j33 = valid as f64;
        // Symmetric 3x3 solve for `[dcx, dcy, dr]`.
        if let Some([dcx, dcy, dr]) = solve_sym_3x3(j11, j12, j13, j22, j23, j33, b1, b2, b3) {
            if dcx.hypot(dcy) < 0.5 * r && (r + dr) > 0.5 {
                cx += dcx;
                cy += dcy;
                r += dr;
            }
        }
    }

    let center = Point2::new(cx, cy);
    let rms_error = radial_rms_error(pts, center, r);
    Some(CircleFit {
        center,
        radius: r,
        rms_error,
    })
}

#[allow(clippy::too_many_arguments)]
fn solve_sym_3x3(
    a11: f64,
    a12: f64,
    a13: f64,
    a22: f64,
    a23: f64,
    a33: f64,
    b1: f64,
    b2: f64,
    b3: f64,
) -> Option<[f64; 3]> {
    let c11 = a22 * a33 - a23 * a23;
    let c12 = a13 * a23 - a12 * a33;
    let c13 = a12 * a23 - a13 * a22;
    let det = a11 * c11 + a12 * c12 + a13 * c13;
    if det.abs() < 1e-10 {
        return None;
    }
    let c22 = a11 * a33 - a13 * a13;
    let c23 = a12 * a13 - a11 * a23;
    let c33 = a11 * a22 - a12 * a12;

    let x1 = (c11 * b1 + c12 * b2 + c13 * b3) / det;
    let x2 = (c12 * b1 + c22 * b2 + c23 * b3) / det;
    let x3 = (c13 * b1 + c23 * b2 + c33 * b3) / det;
    if x1.is_finite() && x2.is_finite() && x3.is_finite() {
        Some([x1, x2, x3])
    } else {
        None
    }
}

fn radial_rms_error(pts: &[Point2], center: Point2, radius: f64) -> f64 {
    let sum_sq: f64 = pts
        .iter()
        .map(|p| {
            let e = p.dist(center) - radius;
            e * e
        })
        .sum();
    (sum_sq / (pts.len() as f64)).sqrt()
}

fn line_chord_stats(pts: &[Point2]) -> (f64, f64) {
    let first = pts[0];
    let last = pts[pts.len() - 1];
    let mut max_dev = 0.0f64;
    let mut sum_sq = 0.0f64;
    for &p in pts {
        let d = point_segment_distance(p, first, last);
        max_dev = max_dev.max(d);
        sum_sq += d * d;
    }
    (max_dev, (sum_sq / (pts.len() as f64)).sqrt())
}

fn try_classify_arc(pts: &[Point2], config: &VectorizeConfig) -> Option<(ArcGeom, f64)> {
    if pts.len() < 8 {
        return None;
    }
    let (max_line_dev, line_rms) = line_chord_stats(pts);
    if max_line_dev < config.min_arc_sagitta_px {
        return None;
    }

    let fit = fit_circle_pratt(pts)?;
    if fit.radius < config.min_arc_radius_px
        || fit.radius > config.max_arc_radius_px
        || fit.rms_error > config.max_arc_rms_error_px
        || fit.rms_error >= 0.42 * line_rms
    {
        return None;
    }

    // Unwrap angles along `pts` relative to `fit.center` to verify monotonic angular progression
    // (rejects S-curves and wiggles) and compute exact sweep & orientation.
    let mut unwrapped = Vec::with_capacity(pts.len());
    let a0 = (pts[0].y - fit.center.y).atan2(pts[0].x - fit.center.x);
    unwrapped.push(a0);
    let mut pos_steps = 0usize;
    let mut neg_steps = 0usize;

    for i in 1..pts.len() {
        let ai = (pts[i].y - fit.center.y).atan2(pts[i].x - fit.center.x);
        let prev = unwrapped[i - 1];
        let mut diff = (ai - prev) % TAU;
        if diff > PI {
            diff -= TAU;
        } else if diff < -PI {
            diff += TAU;
        }
        if diff > 1e-3 {
            pos_steps += 1;
        } else if diff < -1e-3 {
            neg_steps += 1;
        }
        unwrapped.push(prev + diff);
    }

    let total_signed = unwrapped[unwrapped.len() - 1] - unwrapped[0];
    let sweep_rad = total_signed.abs();
    // Require between ~35 degrees and 360 degrees of sweep.
    if !(0.60..=TAU + 0.15).contains(&sweep_rad) {
        return None;
    }

    let total_steps = (pos_steps + neg_steps).max(1);
    let dominant_steps = pos_steps.max(neg_steps);
    if (dominant_steps as f64) / (total_steps as f64) < 0.78 {
        return None;
    }

    let ccw = total_signed > 0.0;
    let end_angle_rad =
        (pts[pts.len() - 1].y - fit.center.y).atan2(pts[pts.len() - 1].x - fit.center.x);

    Some((
        ArcGeom {
            center: fit.center,
            radius: fit.radius,
            start_angle_rad: a0,
            end_angle_rad,
            sweep_rad: sweep_rad.min(TAU),
            ccw,
        },
        fit.rms_error,
    ))
}

// ============================================================================
// 5. Stroke Thickness Measurement, Cap Extension & Axis Regularization
// ============================================================================

/// Measures perpendicular foreground chord width across `mask` at point `p` normal to `dir_unit`.
pub fn measure_perpendicular_chord(
    mask: &BinaryMask,
    p: Point2,
    dir_unit: Point2,
    max_half_span: f64,
) -> f64 {
    let nx = -dir_unit.y;
    let ny = dir_unit.x;
    let step = 0.5f64;
    let max_steps = (max_half_span / step).ceil() as usize;

    // Seed check in 3x3 around `p` in case skeletonized line shifted by 0.5px.
    if mask.get(p.x.round() as i32, p.y.round() as i32) == 0 {
        return 1.0;
    }

    let mut pos_d = 0.0;
    for s in 1..=max_steps {
        let d = (s as f64) * step;
        let qx = (p.x + nx * d).round() as i32;
        let qy = (p.y + ny * d).round() as i32;
        if mask.get(qx, qy) != 0 {
            pos_d = d;
        } else {
            break;
        }
    }

    let mut neg_d = 0.0;
    for s in 1..=max_steps {
        let d = (s as f64) * step;
        let qx = (p.x - nx * d).round() as i32;
        let qy = (p.y - ny * d).round() as i32;
        if mask.get(qx, qy) != 0 {
            neg_d = d;
        } else {
            break;
        }
    }

    (pos_d + neg_d + 1.0).max(1.0)
}

fn measure_segment_thickness(
    mask: &BinaryMask,
    edt: &DistanceField,
    a: Point2,
    b: Point2,
) -> (f64, f64) {
    let len = a.dist(b);
    if len < 1e-6 {
        let r = edt.local_ridge_radius(a.x.round() as i32, a.y.round() as i32) as f64;
        let t = (2.0 * r - 1.0).max(1.0);
        return (t, t);
    }
    let dir = Point2::new((b.x - a.x) / len, (b.y - a.y) / len);

    // Sample interior interval `[0.15, 0.85]` to avoid end-junction inflation.
    let samples = (len.ceil() as usize).clamp(5, 31);
    let mut vals = Vec::with_capacity(samples);
    let mut max_edt_t = 1.0f64;

    for i in 0..samples {
        let frac = if len > 12.0 {
            0.15 + 0.70 * ((i as f64) / ((samples - 1) as f64))
        } else {
            (i as f64) / ((samples - 1) as f64)
        };
        let p = a.lerp(b, frac);
        let r_edt = edt.local_ridge_radius(p.x.round() as i32, p.y.round() as i32) as f64;
        let t_edt = (2.0 * r_edt - 1.0).max(1.0);
        max_edt_t = max_edt_t.max(t_edt);
        let chord = measure_perpendicular_chord(mask, p, dir, (r_edt + 3.0).max(4.0));
        // Chord and EDT agree on clean ridges; take their conservative minimum so crossing
        // lines perpendicular to `dir` never inflate thickness.
        vals.push(chord.min(t_edt + 1.5));
    }

    vals.sort_by(|x, y| x.total_cmp(y));
    let median = vals[vals.len() / 2];
    (median, max_edt_t)
}

/// Extends free endpoints of thick solid strokes outward to their actual foreground cap boundary
/// (compensating for medial-axis thinning inward erosion of `~thickness / 2` at blunt bar ends).
fn extend_thick_segment_caps(mask: &BinaryMask, seg: &mut VectorSegment) {
    if seg.thickness_px < 4.5 || seg.length() < 1.35 * seg.thickness_px {
        return;
    }
    let dir = seg.dir_unit();
    let max_ext = 0.55 * seg.thickness_px + 1.5;
    let step = 0.5f64;
    let max_steps = (max_ext / step).ceil() as usize;

    if !seg.start_is_junction {
        let mut ext = 0.0;
        for s in 1..=max_steps {
            let d = (s as f64) * step;
            let qx = (seg.start.x - dir.x * d).round() as i32;
            let qy = (seg.start.y - dir.y * d).round() as i32;
            if mask.get(qx, qy) != 0 {
                ext = d;
            } else {
                break;
            }
        }
        seg.start.x -= dir.x * ext;
        seg.start.y -= dir.y * ext;
    }

    if !seg.end_is_junction {
        let mut ext = 0.0;
        for s in 1..=max_steps {
            let d = (s as f64) * step;
            let qx = (seg.end.x + dir.x * d).round() as i32;
            let qy = (seg.end.y + dir.y * d).round() as i32;
            if mask.get(qx, qy) != 0 {
                ext = d;
            } else {
                break;
            }
        }
        seg.end.x += dir.x * ext;
        seg.end.y += dir.y * ext;
    }
}

/// Snaps near-horizontal and near-vertical segments (within `tolerance_deg`) to exact
/// orthogonal axes around their midpoints, and welds endpoints connected within 2.5px.
pub fn regularize_orthogonal_segments(segments: &mut [VectorSegment], tolerance_deg: f64) {
    if tolerance_deg <= 0.0 {
        return;
    }
    let tol_rad = tolerance_deg.to_radians();

    let mut snapped = vec![false; segments.len()];
    for (seg_idx, seg) in segments.iter_mut().enumerate() {
        let dx = seg.end.x - seg.start.x;
        let dy = seg.end.y - seg.start.y;
        let len = (dx * dx + dy * dy).sqrt();
        if len < 1e-6 {
            continue;
        }
        let angle = dy.atan2(dx);
        // Check closeness to horizontal (0 or +/-pi) vs vertical (+/-pi/2).
        let dev_h = angle.abs().min((angle.abs() - PI).abs());
        let dev_v = (angle.abs() - FRAC_PI_2).abs();

        if dev_h <= tol_rad {
            let mid_y = 0.5 * (seg.start.y + seg.end.y);
            let sign = if dx >= 0.0 { 1.0 } else { -1.0 };
            let mid_x = 0.5 * (seg.start.x + seg.end.x);
            seg.start = Point2::new(mid_x - 0.5 * len * sign, mid_y);
            seg.end = Point2::new(mid_x + 0.5 * len * sign, mid_y);
            snapped[seg_idx] = true;
        } else if dev_v <= tol_rad {
            let mid_x = 0.5 * (seg.start.x + seg.end.x);
            let sign = if dy >= 0.0 { 1.0 } else { -1.0 };
            let mid_y = 0.5 * (seg.start.y + seg.end.y);
            seg.start = Point2::new(mid_x, mid_y - 0.5 * len * sign);
            seg.end = Point2::new(mid_x, mid_y + 0.5 * len * sign);
            snapped[seg_idx] = true;
        }
    }

    // Shared-vertex junction welding: only weld snapped horizontal <-> vertical
    // corner endpoints within 2.5 px so orthogonal snapping never opens gaps at
    // L/T/X corners, never tilts snapped segments off-axis, and never moves
    // un-snapped angled segments.
    const WELD_RADIUS_PX: f64 = 2.5;
    let total_pts = segments.len() * 2;
    let is_horiz = |s: &VectorSegment| (s.end.y - s.start.y).abs() < 1e-6;
    let is_vert = |s: &VectorSegment| (s.end.x - s.start.x).abs() < 1e-6;
    let get_pt = |segs: &[VectorSegment], idx: usize| -> Point2 {
        let s = &segs[idx / 2];
        if idx % 2 == 0 { s.start } else { s.end }
    };
    let mut parent: Vec<usize> = (0..total_pts).collect();
    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }
    for i in 0..total_pts {
        if !snapped[i / 2] {
            continue;
        }
        let pi = get_pt(segments, i);
        for j in (i + 1)..total_pts {
            if !snapped[j / 2] {
                continue;
            }
            let pj = get_pt(segments, j);
            if (pi.x - pj.x).hypot(pi.y - pj.y) <= WELD_RADIUS_PX {
                let ri = find(&mut parent, i);
                let rj = find(&mut parent, j);
                if ri != rj {
                    parent[rj] = ri;
                }
            }
        }
    }
    let mut clusters: std::collections::BTreeMap<usize, Vec<usize>> =
        std::collections::BTreeMap::new();
    for i in 0..total_pts {
        if snapped[i / 2] {
            clusters.entry(find(&mut parent, i)).or_default().push(i);
        }
    }
    for members in clusters.into_values() {
        if members.len() < 2 {
            continue;
        }
        let mut h_ys = Vec::new();
        let mut v_xs = Vec::new();
        for &m in &members {
            let s = &segments[m / 2];
            if is_horiz(s) {
                h_ys.push(s.start.y);
            } else if is_vert(s) {
                v_xs.push(s.start.x);
            }
        }
        // Only weld genuine orthogonal H/V corners so parallel segments stay untouched.
        if h_ys.is_empty() || v_xs.is_empty() {
            continue;
        }
        let corner_y = h_ys.iter().sum::<f64>() / (h_ys.len() as f64);
        let corner_x = v_xs.iter().sum::<f64>() / (v_xs.len() as f64);
        for &m in &members {
            let s = &mut segments[m / 2];
            if is_horiz(s) {
                s.start.y = corner_y;
                s.end.y = corner_y;
                if m % 2 == 0 {
                    s.start.x = corner_x;
                } else {
                    s.end.x = corner_x;
                }
            } else if is_vert(s) {
                s.start.x = corner_x;
                s.end.x = corner_x;
                if m % 2 == 0 {
                    s.start.y = corner_y;
                } else {
                    s.end.y = corner_y;
                }
            }
        }
    }
}

/// Runs the complete skeletonization and vector line/arc extraction pipeline on a clean `BinaryMask`.
pub fn vectorize_mask(mask: &BinaryMask, config: &VectorizeConfig) -> VectorizeOutput {
    let distance_field = euclidean_distance_transform(mask);
    let skeleton = skeletonize(mask, config.thinning);

    let (chains, skeleton_pixels, junction_count, endpoint_count, raw_chains, pruned_spurs) =
        extract_and_prune_chains(&skeleton, &distance_field, config.min_spur_length_px);

    // Count endpoint usage across chains to know whether a chain tip is a junction.
    let mut node_counts: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
    for ch in &chains {
        *node_counts.entry(ch.start_node).or_insert(0) += 1;
        *node_counts.entry(ch.end_node).or_insert(0) += 1;
    }

    let mut segments = Vec::new();
    let mut arcs = Vec::new();
    let mut next_seg_id = 0usize;
    let mut next_arc_id = 0usize;

    for ch in &chains {
        if ch.points.len() < 2 {
            continue;
        }
        let chain_start_junc = node_counts.get(&ch.start_node).copied().unwrap_or(0) >= 2;
        let chain_end_junc = node_counts.get(&ch.end_node).copied().unwrap_or(0) >= 2;

        let regime_chains = split_chain_at_thickness_transitions(&ch.points, &distance_field);
        let mut subchains = Vec::new();
        for rc in &regime_chains {
            subchains.extend(split_chain_at_sharp_corners(
                rc,
                config.corner_window_px,
                config.corner_split_angle_deg,
            ));
        }
        let num_sub = subchains.len();
        let multi_regime = regime_chains.len() > 1;

        for (sub_idx, sub) in subchains.into_iter().enumerate() {
            if sub.len() < 2 {
                continue;
            }
            if let Some((arc_geom, rms_err)) = try_classify_arc(&sub, config) {
                let mut thick_samples: Vec<f64> = sub
                    .iter()
                    .map(|p| {
                        let r = distance_field
                            .local_ridge_radius(p.x.round() as i32, p.y.round() as i32)
                            as f64;
                        (2.0 * r - 1.0).max(1.0)
                    })
                    .collect();
                thick_samples.sort_by(|a, b| a.total_cmp(b));
                let thickness_px = thick_samples[thick_samples.len() / 2];

                arcs.push(VectorArc {
                    id: next_arc_id,
                    arc: arc_geom,
                    start_pt: sub[0],
                    end_pt: sub[sub.len() - 1],
                    rms_error_px: rms_err,
                    thickness_px,
                });
                next_arc_id += 1;
            } else {
                let poly = douglas_peucker(&sub, config.douglas_peucker_epsilon_px);
                let poly_segs = poly.len().saturating_sub(1);
                for i in 0..poly_segs {
                    let a = poly[i];
                    let b = poly[i + 1];
                    if a.dist(b) < config.min_segment_length_px {
                        continue;
                    }
                    let (thickness_px, max_thickness_px) =
                        measure_segment_thickness(mask, &distance_field, a, b);
                    let start_is_junction =
                        (!multi_regime && (sub_idx > 0 || chain_start_junc)) || i > 0;
                    let end_is_junction = (!multi_regime
                        && (sub_idx + 1 < num_sub || chain_end_junc))
                        || (i + 1 < poly_segs);

                    let mut seg = VectorSegment {
                        id: next_seg_id,
                        start: a,
                        end: b,
                        thickness_px,
                        max_thickness_px,
                        start_is_junction,
                        end_is_junction,
                    };
                    extend_thick_segment_caps(mask, &mut seg);
                    next_seg_id += 1;
                    segments.push(seg);
                }
            }
        }
    }

    regularize_orthogonal_segments(&mut segments, config.ortho_snap_tolerance_deg);

    let metrics = VectorizeMetrics {
        skeleton_pixels,
        junction_count,
        endpoint_count,
        raw_chains,
        pruned_spurs,
        fitted_segments: segments.len(),
        fitted_arcs: arcs.len(),
    };

    VectorizeOutput {
        skeleton,
        distance_field,
        segments,
        arcs,
        metrics,
    }
}
