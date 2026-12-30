// Copyright 2026 The Nimer Project Contributors
// SPDX-License-Identifier: Apache-2.0

//! Core data contracts, calibrated confidence gating, `ScanTraceResult`,
//! `CanonicalDocument`, and `FileReport` definitions.
//!
//! Safety Rule:
//! Every traced architectural element and measurement carries calibrated
//! confidence (`high | medium | low`), `source: "scan"`, and
//! `requires_user_confirmation: true`. Low-confidence items ALWAYS have
//! `usable_for_measurement: false` until explicitly confirmed by a person.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Engine semantic version string.
pub const ENGINE_VERSION: &str = env!("CARGO_PKG_VERSION");

/// 2D point in pixel or meter coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Point2 {
    pub x: f64,
    pub y: f64,
}

impl Point2 {
    #[inline]
    pub const fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }

    #[inline]
    pub fn dist(self, other: Self) -> f64 {
        ((self.x - other.x).powi(2) + (self.y - other.y).powi(2)).sqrt()
    }

    #[inline]
    pub fn dist_sq(self, other: Self) -> f64 {
        (self.x - other.x).powi(2) + (self.y - other.y).powi(2)
    }

    #[inline]
    pub fn midpoint(self, other: Self) -> Self {
        Self {
            x: 0.5 * (self.x + other.x),
            y: 0.5 * (self.y + other.y),
        }
    }

    #[inline]
    pub fn lerp(self, other: Self, t: f64) -> Self {
        Self {
            x: self.x + (other.x - self.x) * t,
            y: self.y + (other.y - self.y) * t,
        }
    }
}

/// Axis-aligned 2D bounding box.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BBox2 {
    pub min: Point2,
    pub max: Point2,
}

impl BBox2 {
    pub fn from_points(pts: &[Point2]) -> Option<Self> {
        let first = *pts.first()?;
        let mut min_x = first.x;
        let mut min_y = first.y;
        let mut max_x = first.x;
        let mut max_y = first.y;
        for p in &pts[1..] {
            min_x = min_x.min(p.x);
            min_y = min_y.min(p.y);
            max_x = max_x.max(p.x);
            max_y = max_y.max(p.y);
        }
        Some(Self {
            min: Point2::new(min_x, min_y),
            max: Point2::new(max_x, max_y),
        })
    }

    #[inline]
    pub fn width(&self) -> f64 {
        (self.max.x - self.min.x).max(0.0)
    }

    #[inline]
    pub fn height(&self) -> f64 {
        (self.max.y - self.min.y).max(0.0)
    }
}

/// Exact 2D circular arc geometry.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ArcGeom {
    pub center: Point2,
    pub radius: f64,
    /// Start angle in radians `[-pi, pi]`.
    pub start_angle_rad: f64,
    /// End angle in radians `[-pi, pi]`.
    pub end_angle_rad: f64,
    /// Positive angular sweep in radians `(0, 2*pi]`.
    pub sweep_rad: f64,
    /// Counter-clockwise traversal from `start_angle_rad` to `end_angle_rad` in image coordinates.
    pub ccw: bool,
}

/// Exact 2D curve in the canonical document (curves stay curves; never flattened).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Curve2 {
    Line {
        start: [f64; 2],
        end: [f64; 2],
    },
    Arc {
        center: [f64; 2],
        radius: f64,
        start_angle_rad: f64,
        end_angle_rad: f64,
        ccw: bool,
    },
}

/// Calibrated confidence bucket for every traced element and measurement.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Confidence {
    Low,
    Medium,
    High,
}

/// Calibration thresholds converting raw feature-classifier score `[0.0, 1.0]`
/// into calibrated `Confidence` tiers. Calibrated solely on clean-room
/// synthetically rendered floor plans.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ClassifierCalibration {
    pub high_threshold: f64,
    pub medium_threshold: f64,
}

impl Default for ClassifierCalibration {
    fn default() -> Self {
        Self {
            high_threshold: 0.74,
            medium_threshold: 0.46,
        }
    }
}

impl ClassifierCalibration {
    #[inline]
    pub fn classify(&self, score: f64) -> Confidence {
        let clamped = score.clamp(0.0, 1.0);
        if clamped >= self.high_threshold {
            Confidence::High
        } else if clamped >= self.medium_threshold {
            Confidence::Medium
        } else {
            Confidence::Low
        }
    }
}

/// Human confirmation stamp recorded once an architect or user verifies a traced item.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Confirmation {
    pub by: String,
    pub at: String,
}

/// Explainable geometric feature evidence backing a classifier decision.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Reason {
    pub feature: String,
    pub score: f64,
    pub detail: String,
}

impl Reason {
    pub fn new(feature: impl Into<String>, score: f64, detail: impl Into<String>) -> Self {
        Self {
            feature: feature.into(),
            score,
            detail: detail.into(),
        }
    }
}

/// Provenance reference back to the source raster sheet and pixel region.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Ref {
    pub file_version: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sheet: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub handles: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ifc_guid: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sketchup_pid: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pdf_paths: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub outline: Vec<[f64; 2]>,
}

impl Ref {
    pub fn scan_outline(sheet: &str, outline: Vec<[f64; 2]>) -> Self {
        Self {
            file_version: "scan-v1".to_string(),
            sheet: Some(sheet.to_string()),
            handles: Vec::new(),
            ifc_guid: None,
            sketchup_pid: None,
            pdf_paths: Vec::new(),
            outline,
        }
    }
}

/// Provenance-tracked measured or judged value.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Val<T> {
    pub value: T,
    pub source: String,
    pub confidence: Confidence,
    pub confidence_score: f64,
    pub requires_user_confirmation: bool,
    pub usable_for_measurement: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub basis: Vec<Ref>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reasons: Vec<Reason>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub confirmed: Option<Confirmation>,
}

impl<T> Val<T> {
    /// Constructs a scan-sourced value enforcing the safety invariant:
    /// - `source` is always `"scan"`
    /// - `requires_user_confirmation` is always `true` prior to human confirmation
    /// - `Confidence::Low` is NEVER `usable_for_measurement` prior to human confirmation
    pub fn from_scan(
        value: T,
        score: f64,
        calibration: ClassifierCalibration,
        scale_provided: bool,
        basis: Vec<Ref>,
        reasons: Vec<Reason>,
    ) -> Self {
        let clamped = score.clamp(0.0, 1.0);
        let confidence = calibration.classify(clamped);
        let usable_for_measurement = scale_provided && confidence != Confidence::Low;
        Self {
            value,
            source: "scan".to_string(),
            confidence,
            confidence_score: clamped,
            requires_user_confirmation: true,
            usable_for_measurement,
            basis,
            reasons,
            confirmed: None,
        }
    }

    /// Constructs a default unconfirmed placeholder (e.g. unmeasured storey height,
    /// since heights cannot be read from a 2D plan scan alone).
    pub fn unconfirmed_default(value: T, detail: &str) -> Self {
        Self {
            value,
            source: "default".to_string(),
            confidence: Confidence::Low,
            confidence_score: 0.0,
            requires_user_confirmation: true,
            usable_for_measurement: false,
            basis: Vec::new(),
            reasons: vec![Reason::new("default_placeholder", 0.0, detail)],
            confirmed: None,
        }
    }

    /// Human confirmation gate unlocking measurement usage after review.
    pub fn confirm_by_user(&mut self, user_id: impl Into<String>, timestamp: impl Into<String>) {
        self.confirmed = Some(Confirmation {
            by: user_id.into(),
            at: timestamp.into(),
        });
        self.requires_user_confirmation = false;
        self.usable_for_measurement = true;
    }
}

/// Visual rendering fill style detected on a traced wall.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WallFillStyle {
    SolidFilled,
    DoubleLine,
    Hatched,
}

/// Topological wall junction type (`L`, `T`, or `X`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum JoinKind {
    L,
    T,
    X,
}

/// Which end (or interior) of a wall participates in a join.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JoinEnd {
    Start,
    End,
    Interior,
}

/// Healed junction connecting two walls.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WallJoin {
    pub at: JoinEnd,
    pub wall: String,
    pub kind: JoinKind,
    pub point_px: Point2,
}

/// A traced architectural wall segment with thickness, corner joins, and confidence.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TracedWall {
    pub id: String,
    pub label: String,
    pub start_px: Point2,
    pub end_px: Point2,
    pub start_m: Point2,
    pub end_m: Point2,
    pub thickness_px: f64,
    pub thickness_m: Val<f64>,
    pub length_m: Val<f64>,
    pub fill_style: WallFillStyle,
    pub joins: Vec<WallJoin>,
    pub hosted_opening_ids: Vec<String>,
    pub source: String,
    pub confidence: Confidence,
    pub confidence_score: f64,
    pub requires_user_confirmation: bool,
    pub usable_for_measurement: bool,
    pub reasons: Vec<Reason>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub confirmed: Option<Confirmation>,
}

impl TracedWall {
    pub fn confirm_by_user(&mut self, user_id: &str, timestamp: &str) {
        self.confirmed = Some(Confirmation {
            by: user_id.to_string(),
            at: timestamp.to_string(),
        });
        self.requires_user_confirmation = false;
        self.usable_for_measurement = true;
        self.thickness_m.confirm_by_user(user_id, timestamp);
        self.length_m.confirm_by_user(user_id, timestamp);
    }
}

/// Rotational swing direction of a hinged door leaf from closed latch position to open leaf position.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SwingDirection {
    CounterClockwise,
    Clockwise,
}

/// A recognized door symbol (wall gap + quarter-circle swing arc + door leaf).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TracedDoor {
    pub id: String,
    pub label: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub host_wall_id: Option<String>,
    pub offset_along_wall_m: f64,
    pub hinge_px: Point2,
    pub latch_px: Point2,
    pub leaf_tip_px: Point2,
    pub width_px: f64,
    pub width_m: Val<f64>,
    pub swing_arc_px: ArcGeom,
    pub swing_direction: SwingDirection,
    pub source: String,
    pub confidence: Confidence,
    pub confidence_score: f64,
    pub requires_user_confirmation: bool,
    pub usable_for_measurement: bool,
    pub reasons: Vec<Reason>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub confirmed: Option<Confirmation>,
}

impl TracedDoor {
    pub fn confirm_by_user(&mut self, user_id: &str, timestamp: &str) {
        self.confirmed = Some(Confirmation {
            by: user_id.to_string(),
            at: timestamp.to_string(),
        });
        self.requires_user_confirmation = false;
        self.usable_for_measurement = true;
        self.width_m.confirm_by_user(user_id, timestamp);
    }
}

/// A recognized window symbol (triple/quadruple thin parallel glazing lines spanning a wall opening).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TracedWindow {
    pub id: String,
    pub label: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub host_wall_id: Option<String>,
    pub offset_along_wall_m: f64,
    pub start_px: Point2,
    pub end_px: Point2,
    pub width_px: f64,
    pub width_m: Val<f64>,
    pub glazing_line_count: usize,
    pub wall_thickness_px: f64,
    pub source: String,
    pub confidence: Confidence,
    pub confidence_score: f64,
    pub requires_user_confirmation: bool,
    pub usable_for_measurement: bool,
    pub reasons: Vec<Reason>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub confirmed: Option<Confirmation>,
}

impl TracedWindow {
    pub fn confirm_by_user(&mut self, user_id: &str, timestamp: &str) {
        self.confirmed = Some(Confirmation {
            by: user_id.to_string(),
            at: timestamp.to_string(),
        });
        self.requires_user_confirmation = false;
        self.usable_for_measurement = true;
        self.width_m.confirm_by_user(user_id, timestamp);
    }
}

/// A recognized stair flight (>= 4 parallel equidistant treads bounded by stringers, optional arrow).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TracedStair {
    pub id: String,
    pub label: String,
    pub start_px: Point2,
    pub end_px: Point2,
    pub bbox_px: BBox2,
    pub width_px: f64,
    pub width_m: Val<f64>,
    pub tread_px: f64,
    pub tread_m: Val<f64>,
    pub tread_count: usize,
    pub riser_count: usize,
    pub has_direction_arrow: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub direction_angle_rad: Option<f64>,
    pub source: String,
    pub confidence: Confidence,
    pub confidence_score: f64,
    pub requires_user_confirmation: bool,
    pub usable_for_measurement: bool,
    pub reasons: Vec<Reason>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub confirmed: Option<Confirmation>,
}

impl TracedStair {
    pub fn confirm_by_user(&mut self, user_id: &str, timestamp: &str) {
        self.confirmed = Some(Confirmation {
            by: user_id.to_string(),
            at: timestamp.to_string(),
        });
        self.requires_user_confirmation = false;
        self.usable_for_measurement = true;
        self.width_m.confirm_by_user(user_id, timestamp);
        self.tread_m.confirm_by_user(user_id, timestamp);
    }
}

/// A closed room region extracted from connected components of the wall-sealed plan mask.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TracedRoom {
    pub id: String,
    pub label: String,
    pub polygon_px: Vec<Point2>,
    pub polygon_m: Vec<Point2>,
    pub area_px2: f64,
    pub area_m2: Val<f64>,
    pub bounding_wall_ids: Vec<String>,
    pub source: String,
    pub confidence: Confidence,
    pub confidence_score: f64,
    pub requires_user_confirmation: bool,
    pub usable_for_measurement: bool,
    pub reasons: Vec<Reason>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub confirmed: Option<Confirmation>,
}

impl TracedRoom {
    pub fn confirm_by_user(&mut self, user_id: &str, timestamp: &str) {
        self.confirmed = Some(Confirmation {
            by: user_id.to_string(),
            at: timestamp.to_string(),
        });
        self.requires_user_confirmation = false;
        self.usable_for_measurement = true;
        self.area_m2.confirm_by_user(user_id, timestamp);
    }
}

/// Unclassified vector primitive preserved as raw drafting geometry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum UnclassifiedPrimitive {
    Line {
        start_px: Point2,
        end_px: Point2,
        thickness_px: f64,
    },
    Arc {
        arc_px: ArcGeom,
        thickness_px: f64,
    },
}

/// Summary diagnostics from preprocessing and deskewing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PreprocessMetrics {
    pub width: u32,
    pub height: u32,
    pub detected_skew_deg: f64,
    pub inverted_blueprint: bool,
    pub foreground_pixels: usize,
    pub noise_pixels_removed: usize,
    pub threshold_method: String,
}

/// Summary diagnostics from skeletonization and vectorization.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VectorizeMetrics {
    pub skeleton_pixels: usize,
    pub junction_count: usize,
    pub endpoint_count: usize,
    pub raw_chains: usize,
    pub pruned_spurs: usize,
    pub fitted_segments: usize,
    pub fitted_arcs: usize,
}

/// Full recognition output of `nimer-scan-cad`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScanTraceResult {
    pub engine_version: String,
    pub px_per_meter: f64,
    pub scale_user_provided: bool,
    pub preprocess: PreprocessMetrics,
    pub vectorize: VectorizeMetrics,
    pub walls: Vec<TracedWall>,
    pub doors: Vec<TracedDoor>,
    pub windows: Vec<TracedWindow>,
    pub stairs: Vec<TracedStair>,
    pub rooms: Vec<TracedRoom>,
    pub unclassified: Vec<UnclassifiedPrimitive>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ocr_texts: Vec<crate::ocr::RecognizedTextLine>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale_hint: Option<crate::ocr::ScanScaleHint>,
}

// ============================================================================
// CanonicalDocument
// ============================================================================

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LayerRecord {
    pub id: String,
    pub name: String,
    pub color_rgba: [u8; 4],
    pub line_weight_mm: f64,
    pub linetype: String,
    pub visible: bool,
    pub locked: bool,
    pub frozen: bool,
    pub plottable: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DraftingRecord {
    pub id: String,
    pub record_type: String,
    pub layer_id: String,
    pub geometry: Curve2,
    pub refs: Vec<Ref>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub original_blob_key: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lock: Option<serde_json::Value>,
    pub ext: BTreeMap<String, serde_json::Value>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LocalizedText {
    pub he: String,
    pub en: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StoreyRecord {
    pub id: String,
    pub name: LocalizedText,
    pub order: i32,
    pub elevation: Val<f64>,
    pub floor_to_floor: Val<f64>,
    pub plan_transform: [f64; 6],
    pub heights_confirmed: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BuildingWallJoin {
    pub at: String,
    pub wall: String,
    pub kind: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BuildingWall {
    pub id: String,
    pub label: String,
    pub storey: String,
    pub axis: Vec<Curve2>,
    pub thickness: Val<f64>,
    pub base: Val<f64>,
    pub height: Val<f64>,
    pub exterior: Val<bool>,
    pub role: Val<String>,
    pub joins: Vec<BuildingWallJoin>,
    pub refs: Vec<Ref>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lock: Option<serde_json::Value>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SwingRecord {
    pub hinge: [f64; 2],
    pub direction: SwingDirection,
    pub angle_rad: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BuildingOpening {
    pub id: String,
    pub label: String,
    pub storey: String,
    pub host: String,
    pub offset: f64,
    pub kind: String,
    pub width: Val<f64>,
    pub clear_width: Option<Val<f64>>,
    pub height: Val<f64>,
    pub sill: Val<f64>,
    pub swing: Option<SwingRecord>,
    /// Derived opening center in metres (hinge/latch midpoint for doors, start/end midpoint for windows).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub derived_center: Option<[f64; 2]>,
    /// Derived opening axis angle in degrees (counter-clockwise from +X in document coordinates).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub derived_rotation_deg: Option<f64>,
    pub refs: Vec<Ref>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lock: Option<serde_json::Value>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StairFlight {
    pub start: [f64; 2],
    pub end: [f64; 2],
    pub riser_count: usize,
    pub tread_count: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BuildingStair {
    pub id: String,
    pub label: String,
    pub storey: String,
    pub to_storey: Option<String>,
    pub flights: Vec<StairFlight>,
    pub riser: Val<f64>,
    pub tread: Val<f64>,
    pub width: Val<f64>,
    pub refs: Vec<Ref>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lock: Option<serde_json::Value>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpaceBoundaryEdge {
    pub wall: String,
    pub side: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BuildingSpace {
    pub id: String,
    pub label: String,
    pub storey: String,
    pub name: String,
    pub boundary: Vec<SpaceBoundaryEdge>,
    pub polygon: Vec<[f64; 2]>,
    pub area_m2: f64,
    pub measured_area_m2: Val<f64>,
    #[serde(rename = "use")]
    pub room_use: Val<String>,
    pub ceiling: Val<f64>,
    pub stated_area: Option<Val<f64>>,
    pub refs: Vec<Ref>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lock: Option<serde_json::Value>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BuildingModel {
    pub storeys: Vec<StoreyRecord>,
    pub walls: Vec<BuildingWall>,
    pub openings: Vec<BuildingOpening>,
    pub slabs: Vec<serde_json::Value>,
    pub roofs: Vec<serde_json::Value>,
    pub stairs: Vec<BuildingStair>,
    pub spaces: Vec<BuildingSpace>,
}

/// Canonical Document JSON envelope.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CanonicalDocument {
    pub schema_version: u32,
    pub engine_version: String,
    pub units: String,
    pub survey_offset: [f64; 3],
    pub tolerance_m: f64,
    pub layers: Vec<LayerRecord>,
    pub drafting: Vec<DraftingRecord>,
    pub shapes: Vec<serde_json::Value>,
    pub definitions: Vec<serde_json::Value>,
    pub instances: Vec<serde_json::Value>,
    pub building: BuildingModel,
}

// ============================================================================
// FileReport
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReportCounts {
    pub understood: usize,
    pub kept_opaque: usize,
    pub approximated: usize,
    pub lost: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReportItem {
    pub status: String,
    pub handle: String,
    pub entity_type: String,
    pub sheet: String,
    pub message_he: String,
    pub message_en: String,
}

/// Standardized codec/tracer `FileReport`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileReport {
    pub codec: String,
    pub codec_version: String,
    pub format: String,
    pub format_version: String,
    pub operation: String,
    pub counts: ReportCounts,
    pub items: Vec<ReportItem>,
    pub font_substitutions: Vec<serde_json::Value>,
    pub warnings: Vec<String>,
}

/// Combined output bundle produced by a trace pass.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScanTraceBundle {
    pub trace: ScanTraceResult,
    pub document: CanonicalDocument,
    pub report: FileReport,
}
