// Copyright 2026 Nimer Contributors
// SPDX-License-Identifier: Apache-2.0

//! Comprehensive unit and end-to-end integration tests for `nimer-scan-cad`.

use image::{GrayImage, ImageFormat};
use nimer_scan_cad::preprocess::{
    AdaptiveThresholdMethod, BinaryMask, GrayBuffer, PreprocessConfig, StructuringElement,
    adaptive_threshold, deskew_gray, estimate_skew_angle_deg, morphological_close,
    morphological_open, preprocess_raster, remove_salt_and_pepper,
};
use nimer_scan_cad::synthetic::{
    ScannerDegradation, generate_synthetic_plan, run_synthetic_benchmark,
};
use nimer_scan_cad::types::{
    CanonicalDocument, ClassifierCalibration, Confidence, FileReport, JoinKind, Point2, Val,
    WallFillStyle,
};
use nimer_scan_cad::vectorize::{
    ThinningMethod, VectorizeConfig, douglas_peucker, euclidean_distance_transform,
    fit_circle_kasa, fit_circle_pratt, regularize_orthogonal_segments, skeletonize, vectorize_mask,
};
use nimer_scan_cad::{PipelineConfig, trace_grayscale, trace_image_bytes};
use std::f64::consts::{FRAC_PI_2, PI};
use std::io::Cursor;

#[test]
fn adaptive_threshold_sauvola_and_bradley_overcome_steep_illumination_gradient() {
    let w = 240u32;
    let h = 180u32;
    let mut data = vec![0u8; (w * h) as usize];
    // Paper brightness ranges steeply from 135 (left shadow) to 250 (right bright lamp).
    for y in 0..h {
        for x in 0..w {
            let paper = 135.0 + 115.0 * ((x as f64) / (w as f64));
            let is_line = ((86..=90).contains(&y) && (20..=220).contains(&x))
                || ((118..=122).contains(&x) && (20..=160).contains(&y));
            let luma = if is_line { paper * 0.28 } else { paper };
            data[(y * w + x) as usize] = luma.round() as u8;
        }
    }
    let gray = GrayBuffer::new(w, h, data).expect("valid buffer");

    let sauvola = adaptive_threshold(&gray, AdaptiveThresholdMethod::default());
    assert_eq!(sauvola.get(30, 88), 1, "line in shadow must be detected");
    assert_eq!(
        sauvola.get(205, 88),
        1,
        "line in bright zone must be detected"
    );
    assert_eq!(
        sauvola.get(30, 30),
        0,
        "shaded paper background must stay 0"
    );
    assert_eq!(
        sauvola.get(205, 30),
        0,
        "bright paper background must stay 0"
    );

    let bradley = adaptive_threshold(
        &gray,
        AdaptiveThresholdMethod::Bradley {
            window_radius: 20,
            t: 0.18,
        },
    );
    assert_eq!(bradley.get(30, 88), 1);
    assert_eq!(bradley.get(205, 88), 1);
    assert_eq!(bradley.get(30, 30), 0);
    assert_eq!(bradley.get(205, 30), 0);
}

#[test]
fn blueprint_dark_background_is_automatically_inverted() {
    let sample = generate_synthetic_plan(
        0,
        Some(ScannerDegradation {
            skew_deg: 0.8,
            illumination_gradient: 25.0,
            paper_grain: 4.0,
            salt_pepper_prob: 0.001,
            blueprint_inverted: true,
        }),
    );
    assert!(sample.image.median_luma() < 80);
    let out = preprocess_raster(&sample.image, &PreprocessConfig::default());
    assert!(out.metrics.inverted_blueprint);
    assert!((out.metrics.detected_skew_deg - 0.8).abs() < 0.10);
}

#[test]
fn morphological_open_close_and_thin_line_safe_denoising() {
    let mut mask = BinaryMask::new_zero(80, 80);
    // Solid 11x30 bar with an interior white salt pinhole at (25, 40)
    for y in 35..=45 {
        for x in 15..=45 {
            mask.set(x, y, 1);
        }
    }
    mask.set(25, 40, 0);
    // Isolated 1px and 2px pepper speckles
    mask.set(5, 5, 1);
    mask.set(70, 10, 1);
    mask.set(71, 10, 1);
    // 1-pixel thin architectural line of length 35px
    for x in 15..50 {
        mask.set(x, 65, 1);
    }

    // Standard textbook morphological opening removes isolated 1px pepper and closes 1px pinhole:
    let opened = morphological_open(&mask, StructuringElement::Cross3x3);
    assert_eq!(opened.get(5, 5), 0);
    let closed = morphological_close(&mask, StructuringElement::Square3x3);
    assert_eq!(closed.get(25, 40), 1);

    // Thin-line-safe salt-and-pepper filter removes speckles, heals pinhole, AND keeps 1px line!
    let (cleaned, changed) = remove_salt_and_pepper(&mask, 6, 6);
    assert!(changed >= 4);
    assert_eq!(cleaned.get(5, 5), 0, "1px pepper speckle removed");
    assert_eq!(cleaned.get(70, 10), 0, "2px pepper speckle removed");
    assert_eq!(cleaned.get(25, 40), 1, "interior salt pinhole healed");
    assert_eq!(
        cleaned.get(30, 65),
        1,
        "1px thin architectural line preserved"
    );
}

#[test]
fn deskew_projection_profile_recovers_exact_scanner_skew() {
    let w = 420u32;
    let h = 320u32;
    let mut base = GrayBuffer::new(w, h, vec![245u8; (w * h) as usize]).unwrap();
    // Draw orthogonal grid of architectural walls
    for x in 60..360 {
        for dy in 0..8 {
            base.set(x, 70 + dy, 25);
            base.set(x, 240 + dy, 25);
        }
    }
    for y in 70..248 {
        for dx in 0..8 {
            base.set(60 + dx, y, 25);
            base.set(210 + dx, y, 25);
            base.set(352 + dx, y, 25);
        }
    }

    // Rotate by +1.75 deg (meaning deskew_gray with -1.75 creates +1.75 skew)
    let skewed = deskew_gray(&base, -1.75, 245);
    let bin = adaptive_threshold(&skewed, AdaptiveThresholdMethod::default());
    let detected = estimate_skew_angle_deg(&bin, 10.0);
    assert!(
        (detected - 1.75).abs() < 0.08,
        "expected ~1.75 deg, got {detected:.4} deg"
    );
}

#[test]
fn edt_and_zhang_suen_guo_hall_thinning_preserve_topology() {
    let mut mask = BinaryMask::new_zero(120, 120);
    // Draw a 11px thick T-junction: horizontal bar y=35..=45, x=15..=105; vertical stem x=55..=65, y=40..=100.
    for y in 35..=45 {
        for x in 15..=105 {
            mask.set(x, y, 1);
        }
    }
    for y in 40..=100 {
        for x in 55..=65 {
            mask.set(x, y, 1);
        }
    }

    let edt = euclidean_distance_transform(&mask);
    let center_r = edt.get(35, 40);
    assert!(
        (center_r - 6.0).abs() < 0.01,
        "11px bar center must have exact EDT=6.0 (2*6-1 = 11), got {center_r}"
    );

    for method in [ThinningMethod::ZhangSuen, ThinningMethod::GuoHall] {
        let skel = skeletonize(&mask, method);
        let skel_px = skel.foreground_count();
        assert!(
            skel_px > 100 && skel_px < 220,
            "1px skeleton count out of expected range for {method:?}: {skel_px}"
        );

        // Verify skeleton stays connected as 1 single 8-connected component!
        let w = skel.width as usize;
        let h = skel.height as usize;
        let start = skel
            .data
            .iter()
            .position(|&v| v != 0)
            .expect("non-empty skeleton");
        let mut visited = vec![false; w * h];
        let mut stack = vec![(start % w, start / w)];
        visited[start] = true;
        let mut reached = 0usize;
        while let Some((cx, cy)) = stack.pop() {
            reached += 1;
            for dy in -1i32..=1 {
                for dx in -1i32..=1 {
                    let nx = cx as i32 + dx;
                    let ny = cy as i32 + dy;
                    if nx >= 0 && ny >= 0 && (nx as usize) < w && (ny as usize) < h {
                        let idx = (ny as usize) * w + (nx as usize);
                        if skel.data[idx] != 0 && !visited[idx] {
                            visited[idx] = true;
                            stack.push((nx as usize, ny as usize));
                        }
                    }
                }
            }
        }
        assert_eq!(
            reached, skel_px,
            "thinning {method:?} broke topological connectivity"
        );
    }
}

#[test]
fn kasa_and_pratt_circle_fit_quarter_circle_door_swing_and_axis_snap() {
    let center = Point2::new(150.0, 220.0);
    let radius = 48.0;
    let mut pts = Vec::new();
    for i in 0..=36 {
        let theta = (i as f64 / 36.0) * FRAC_PI_2;
        // Deterministic tiny sub-pixel quantization noise
        let jitter = if i % 2 == 0 { 0.18 } else { -0.18 };
        let r = radius + jitter;
        pts.push(Point2::new(
            center.x + r * theta.cos(),
            center.y + r * theta.sin(),
        ));
    }

    let kasa = fit_circle_kasa(&pts).expect("kasa fit");
    let pratt = fit_circle_pratt(&pts).expect("pratt fit");

    assert!((kasa.radius - radius).abs() < 1.5);
    assert!(
        (pratt.radius - radius).abs() < 0.35,
        "Pratt + Gauss-Newton radius error too large: {}",
        pratt.radius
    );
    assert!(pratt.center.dist(center) < 0.45);
    assert!(pratt.rms_error < 0.25);

    // Douglas-Peucker simplifies collinear points with slight noise to 2 endpoints
    let line_pts: Vec<Point2> = (0..=20)
        .map(|i| Point2::new(10.0 + (i as f64) * 5.0, 40.0 + ((i % 2) as f64) * 0.4))
        .collect();
    let simplified = douglas_peucker(&line_pts, 1.0);
    assert_eq!(simplified.len(), 2);

    // Orthogonal snap within 3.5 degrees
    let angle = 2.1f64.to_radians();
    let mut segs = vec![nimer_scan_cad::vectorize::VectorSegment {
        id: 0,
        start: Point2::new(0.0, 0.0),
        end: Point2::new(100.0 * angle.cos(), 100.0 * angle.sin()),
        thickness_px: 10.0,
        max_thickness_px: 10.0,
        start_is_junction: false,
        end_is_junction: false,
    }];
    regularize_orthogonal_segments(&mut segs, 3.5);
    assert!(
        (segs[0].start.y - segs[0].end.y).abs() < 1e-9,
        "2.1-deg near-horizontal segment must snap horizontal"
    );
}

#[test]
fn recognizes_x_l_t_corners_and_four_closed_rooms() {
    // Render a 4-room plan with an interior X-crossing (vertical & horizontal interior walls crossing)
    let w = 600u32;
    let h = 500u32;
    let mut gray = GrayBuffer::new(w, h, vec![245u8; (w * h) as usize]).unwrap();

    let mut draw_rect = |x0: u32, y0: u32, x1: u32, y1: u32| {
        for y in y0..=y1 {
            for x in x0..=x1 {
                gray.set(x, y, 20);
            }
        }
    };

    // Outer box (100..500, 80..420), thickness 13px
    draw_rect(94, 74, 506, 86); // North
    draw_rect(94, 414, 506, 426); // South
    draw_rect(94, 74, 106, 426); // West
    draw_rect(494, 74, 506, 426); // East
    // Crossing interior walls at x=300 and y=250, thickness 9px -> creates 4 L-corners, 4 T-junctions, and 1 X-crossing!
    draw_rect(296, 80, 304, 420);
    draw_rect(100, 246, 500, 254);

    let bundle = trace_grayscale(&gray, Some(50.0), "png", &PipelineConfig::default());
    assert_eq!(bundle.trace.walls.len(), 6, "expected 6 structural walls");
    assert_eq!(bundle.trace.rooms.len(), 4, "expected 4 closed rooms");

    let has_l = bundle
        .trace
        .walls
        .iter()
        .any(|w| w.joins.iter().any(|j| j.kind == JoinKind::L));
    let has_t = bundle
        .trace
        .walls
        .iter()
        .any(|w| w.joins.iter().any(|j| j.kind == JoinKind::T));
    let has_x = bundle
        .trace
        .walls
        .iter()
        .any(|w| w.joins.iter().any(|j| j.kind == JoinKind::X));
    assert!(has_l, "must detect L-corners");
    assert!(has_t, "must detect T-junctions");
    assert!(has_x, "must detect X-crossing");
}

#[test]
fn recognizes_solid_double_line_and_hatched_walls_doors_windows_stairs_and_rooms() {
    let cfg = PipelineConfig::default();
    // Seed 0 = SolidFilled, Seed 1 = DoubleLine, Seed 2 = Hatched
    let styles = [
        (0u64, WallFillStyle::SolidFilled),
        (1u64, WallFillStyle::DoubleLine),
        (2u64, WallFillStyle::Hatched),
    ];

    for (seed, expected_style) in styles {
        let sample = generate_synthetic_plan(seed, None);
        let bundle = trace_grayscale(
            &sample.image,
            Some(sample.ground_truth.px_per_meter),
            "png",
            &cfg,
        );

        assert!(
            bundle
                .trace
                .walls
                .iter()
                .any(|w| w.fill_style == expected_style),
            "seed {seed} must detect {expected_style:?} walls"
        );
        assert_eq!(
            bundle.trace.doors.len(),
            3,
            "seed {seed} must detect all 3 doors"
        );
        assert!(
            bundle.trace.windows.len() >= 3,
            "seed {seed} must detect windows"
        );
        assert_eq!(
            bundle.trace.stairs.len(),
            1,
            "seed {seed} must detect the stair flight"
        );
        let stair = &bundle.trace.stairs[0];
        assert!(stair.tread_count >= 5);
        assert!(
            stair.has_direction_arrow,
            "seed {seed} stair walking-line arrow must be detected"
        );
        let dir = stair.direction_angle_rad.expect("arrow angle");
        assert!(
            (dir - FRAC_PI_2).abs() < 0.25 || (dir.abs() - PI).abs() < 2.0,
            "valid stair direction angle"
        );

        // Verify both CW and CCW door swings are properly distinguished
        for gd in &sample.ground_truth.doors {
            let gmid = gd.hinge_px.midpoint(gd.latch_px);
            let matched = bundle
                .trace
                .doors
                .iter()
                .min_by(|a, b| {
                    a.hinge_px
                        .midpoint(a.latch_px)
                        .dist(gmid)
                        .total_cmp(&b.hinge_px.midpoint(b.latch_px).dist(gmid))
                })
                .expect("matched door");
            assert_eq!(matched.swing_direction, gd.swing_direction);
        }
    }
}

#[test]
fn safety_rule_confidence_gating_and_human_confirmation_invariant() {
    let cal = ClassifierCalibration::default();

    // 1. Low-confidence value is NEVER usable for measurement prior to human confirmation,
    // even when scale is provided!
    let mut low_val = Val::from_scan(0.90, 0.28, cal, true, Vec::new(), Vec::new());
    assert_eq!(low_val.source, "scan");
    assert_eq!(low_val.confidence, Confidence::Low);
    assert!(low_val.requires_user_confirmation);
    assert!(
        !low_val.usable_for_measurement,
        "low confidence must NEVER be usable_for_measurement without human confirmation"
    );

    // Confirming by a human unlocks measurement use and records who & when:
    low_val.confirm_by_user("architect-42", "2026-12-28T10:00:00Z");
    assert!(!low_val.requires_user_confirmation);
    assert!(low_val.usable_for_measurement);
    assert_eq!(low_val.confirmed.as_ref().unwrap().by, "architect-42");

    // 2. When scale (`px_per_meter`) is NOT user-provided, even high-confidence geometry
    // is blocked from dimensional measurement until scale & element are confirmed!
    let sample = generate_synthetic_plan(0, None);
    let unscaled = trace_grayscale(&sample.image, None, "png", &PipelineConfig::default());
    assert!(!unscaled.trace.scale_user_provided);
    for w in &unscaled.trace.walls {
        assert!(w.requires_user_confirmation);
        assert!(!w.usable_for_measurement);
        assert!(!w.thickness_m.usable_for_measurement);
    }
    for d in &unscaled.trace.doors {
        assert!(d.requires_user_confirmation);
        assert!(!d.usable_for_measurement);
    }
}

#[test]
fn png_jpeg_tiff_encoding_and_canonical_json_contracts_roundtrip() {
    let sample = generate_synthetic_plan(4, None);
    let raw_img = GrayImage::from_raw(
        sample.image.width,
        sample.image.height,
        sample.image.data.clone(),
    )
    .unwrap();

    for fmt in [ImageFormat::Png, ImageFormat::Jpeg, ImageFormat::Tiff] {
        let mut encoded = Vec::new();
        raw_img
            .write_to(&mut Cursor::new(&mut encoded), fmt)
            .expect("encode image");

        let bundle =
            trace_image_bytes(&encoded, Some(50.0), &PipelineConfig::default()).expect("trace");
        assert!(bundle.trace.walls.len() >= 5);
        assert_eq!(bundle.trace.doors.len(), 3);
        assert_eq!(bundle.trace.stairs.len(), 1);

        // Verify CanonicalDocument & FileReport JSON contracts serialize & deserialize cleanly
        let doc_json = serde_json::to_string(&bundle.document).expect("doc json");
        let parsed_doc: CanonicalDocument = serde_json::from_str(&doc_json).expect("parse doc");
        assert_eq!(parsed_doc.schema_version, 1);
        assert_eq!(parsed_doc.units, "m");
        assert!(!parsed_doc.building.walls.is_empty());
        assert!(!parsed_doc.building.openings.is_empty());

        let rep_json = serde_json::to_string(&bundle.report).expect("report json");
        let parsed_rep: FileReport = serde_json::from_str(&rep_json).expect("parse report");
        assert_eq!(parsed_rep.codec, "nimer-scan-cad");
        assert_eq!(parsed_rep.counts.lost, 0);
        assert!(parsed_rep.counts.understood >= 10);
        assert!(
            parsed_rep
                .items
                .iter()
                .all(|it| !it.message_he.is_empty() && !it.message_en.is_empty()),
            "every FileReport item must carry bilingual Hebrew and English messages"
        );
    }

    // Verify Standalone vectorize_mask check as well
    let pre = preprocess_raster(&sample.image, &PreprocessConfig::default());
    let vec_out = vectorize_mask(&pre.binary, &VectorizeConfig::default());
    assert!(vec_out.arcs.len() >= 3);
}

#[test]
fn synthetic_benchmark_end_to_end_accuracy_gate() {
    let summary = run_synthetic_benchmark(12, &PipelineConfig::default());
    assert_eq!(
        summary.safety_rule_violations, 0,
        "zero safety rule violations permitted"
    );
    assert!(
        summary.mean_deskew_error_deg < 0.05,
        "deskew MAE must be < 0.05 deg, got {}",
        summary.mean_deskew_error_deg
    );
    assert!(
        summary.walls.f1 >= 0.85,
        "wall F1 below threshold: {}",
        summary.walls.f1
    );
    assert!(
        summary.doors.f1 >= 0.95,
        "door F1 below threshold: {}",
        summary.doors.f1
    );
    assert!(
        summary.windows.f1 >= 0.82,
        "window F1 below threshold: {}",
        summary.windows.f1
    );
    assert!(
        summary.stairs.f1 >= 0.95,
        "stair F1 below threshold: {}",
        summary.stairs.f1
    );
    assert!(
        summary.rooms.f1 >= 0.88,
        "room F1 below threshold: {}",
        summary.rooms.f1
    );
}

#[test]
fn preserves_real_angled_facade_and_snaps_only_micro_jitter() {
    use nimer_scan_cad::{adaptive_config_for_image, trace_grayscale_adaptive};

    let cfg = VectorizeConfig::default();
    assert!((cfg.ortho_snap_tolerance_deg - 0.22).abs() < 1e-9);

    // 1. Unit check: 1.5° wall is preserved, 0.15° micro-jitter snaps to exact 0°.
    let a_angled = 1.5f64.to_radians();
    let a_jitter = 0.15f64.to_radians();
    let mut segs = vec![
        nimer_scan_cad::vectorize::VectorSegment {
            id: 0,
            start: Point2::new(0.0, 0.0),
            end: Point2::new(200.0 * a_angled.cos(), 200.0 * a_angled.sin()),
            thickness_px: 12.0,
            max_thickness_px: 12.0,
            start_is_junction: false,
            end_is_junction: false,
        },
        nimer_scan_cad::vectorize::VectorSegment {
            id: 1,
            start: Point2::new(0.0, 0.0),
            end: Point2::new(200.0 * a_jitter.cos(), 200.0 * a_jitter.sin()),
            thickness_px: 12.0,
            max_thickness_px: 12.0,
            start_is_junction: false,
            end_is_junction: false,
        },
    ];
    regularize_orthogonal_segments(&mut segs, cfg.ortho_snap_tolerance_deg);
    let preserved_deg = (segs[0].end.y - segs[0].start.y)
        .atan2(segs[0].end.x - segs[0].start.x)
        .to_degrees()
        .abs();
    assert!(
        (preserved_deg - 1.5).abs() < 1e-6,
        "1.5 deg angled wall must not snap to 0 deg, got {preserved_deg:.4} deg"
    );
    assert!(
        (segs[1].start.y - segs[1].end.y).abs() < 1e-9,
        "0.15 deg micro-jitter must snap to exact horizontal"
    );

    // 2. End-to-end synthetic room with 3 orthogonal walls and a 1.5° angled north facade.
    let w = 720u32;
    let h = 520u32;
    let mut gray = GrayBuffer::new(w, h, vec![245u8; (w * h) as usize]).unwrap();

    let mut draw_thick_line = |ax: f64, ay: f64, bx: f64, by: f64, thick: f64| {
        let half = 0.5 * thick;
        let dx = bx - ax;
        let dy = by - ay;
        let len = dx.hypot(dy);
        let ux = dx / len;
        let uy = dy / len;
        let x0 = (ax.min(bx) - half - 2.0).floor().max(0.0) as u32;
        let x1 = (ax.max(bx) + half + 2.0).ceil().min((w - 1) as f64) as u32;
        let y0 = (ay.min(by) - half - 2.0).floor().max(0.0) as u32;
        let y1 = (ay.max(by) + half + 2.0).ceil().min((h - 1) as f64) as u32;
        for y in y0..=y1 {
            for x in x0..=x1 {
                let rx = x as f64 - ax;
                let ry = y as f64 - ay;
                let along = rx * ux + ry * uy;
                let perp = (-rx * uy + ry * ux).abs();
                if along >= -half && along <= len + half && perp <= half {
                    gray.set(x, y, 20);
                }
            }
        }
    };

    // North facade rises by 520 * tan(1.5°) ≈ 13.6 px across 520 px span!
    let rise = 520.0 * a_angled.tan();
    draw_thick_line(100.0, 120.0, 620.0, 120.0 + rise, 12.0); // Angled north facade (+1.5°)
    draw_thick_line(100.0, 400.0, 620.0, 400.0, 12.0); // South orthogonal
    draw_thick_line(100.0, 120.0, 100.0, 400.0, 12.0); // West orthogonal
    draw_thick_line(620.0, 120.0 + rise, 620.0, 400.0, 12.0); // East orthogonal

    let mut run_cfg = adaptive_config_for_image(w, h, Some(50.0));
    run_cfg.preprocess.enable_deskew = false;
    let bundle = trace_grayscale(&gray, Some(50.0), "png", &run_cfg);
    assert_eq!(bundle.trace.walls.len(), 4, "expected 4 walls");

    let north_wall = bundle
        .trace
        .walls
        .iter()
        .min_by(|a, b| {
            let ma = 0.5 * (a.start_px.y + a.end_px.y);
            let mb = 0.5 * (b.start_px.y + b.end_px.y);
            ma.total_cmp(&mb)
        })
        .expect("north wall");
    let dy = north_wall.end_px.y - north_wall.start_px.y;
    let dx = north_wall.end_px.x - north_wall.start_px.x;
    let angle_deg = dy.atan2(dx).to_degrees();
    let dev_from_h = angle_deg.abs().min((angle_deg.abs() - 180.0).abs());
    assert!(
        dev_from_h > 0.9 && dev_from_h < 2.2,
        "north facade 1.5 deg angle must be preserved end-to-end, got {dev_from_h:.3} deg"
    );

    // Also verify default adaptive call runs cleanly without panics.
    let adaptive_bundle = trace_grayscale_adaptive(&gray, Some(50.0), "png");
    assert_eq!(adaptive_bundle.trace.rooms.len(), 1);
}

#[test]
fn adaptive_config_recovers_walls_and_rooms_at_low_and_high_dpi() {
    use nimer_scan_cad::{adaptive_config_for_image, trace_grayscale_adaptive};

    // 1. Verify adaptive scaling formulas (both explicit px_per_meter and diagonal fallback).
    let low_cfg = adaptive_config_for_image(420, 340, Some(25.0));
    let ref_cfg = adaptive_config_for_image(920, 740, Some(50.0));
    let high_cfg = adaptive_config_for_image(2520, 2040, Some(150.0));
    assert!(
        low_cfg.vectorize.douglas_peucker_epsilon_px < ref_cfg.vectorize.douglas_peucker_epsilon_px
    );
    assert!(
        high_cfg.vectorize.douglas_peucker_epsilon_px
            > ref_cfg.vectorize.douglas_peucker_epsilon_px
    );
    assert!(low_cfg.vectorize.min_spur_length_px < high_cfg.vectorize.min_spur_length_px);
    assert!(low_cfg.recognize.min_wall_length_px < high_cfg.recognize.min_wall_length_px);
    assert!(low_cfg.recognize.max_wall_thickness_px < high_cfg.recognize.max_wall_thickness_px);
    assert!(low_cfg.recognize.min_room_area_px2 < high_cfg.recognize.min_room_area_px2);
    assert!((high_cfg.vectorize.ortho_snap_tolerance_deg - 0.22).abs() < 1e-9);

    let unset_2k = adaptive_config_for_image(1600, 1200, None); // diag = 2000 px -> scale = 1.0
    let unset_4k = adaptive_config_for_image(3200, 2400, None); // diag = 4000 px -> scale = 2.0
    assert!(
        (unset_2k.recognize.min_wall_length_px - ref_cfg.recognize.min_wall_length_px).abs() < 1e-6
    );
    assert!(
        (unset_4k.recognize.min_wall_length_px - 2.0 * unset_2k.recognize.min_wall_length_px).abs()
            < 1e-6
    );
    assert!(
        (unset_4k.recognize.min_room_area_px2 - 4.0 * unset_2k.recognize.min_room_area_px2).abs()
            < 1e-6
    );

    // 2. Render identical 4-room plan (8.0 m x 6.0 m outer box + crossing interior walls)
    //    at BOTH low DPI (25 px/m) and high DPI (150 px/m = 6x linear resolution!).
    for ppm in [25.0f64, 150.0f64] {
        let w = (12.0 * ppm).round() as u32;
        let h = (10.0 * ppm).round() as u32;
        let mut gray = GrayBuffer::new(w, h, vec![245u8; (w * h) as usize]).unwrap();

        let draw_box_m = |g: &mut GrayBuffer, x0_m: f64, y0_m: f64, x1_m: f64, y1_m: f64| {
            let x0 = (x0_m * ppm).round().max(0.0) as u32;
            let y0 = (y0_m * ppm).round().max(0.0) as u32;
            let x1 = (x1_m * ppm).round().min((w - 1) as f64) as u32;
            let y1 = (y1_m * ppm).round().min((h - 1) as f64) as u32;
            for y in y0..=y1 {
                for x in x0..=x1 {
                    g.set(x, y, 20);
                }
            }
        };

        let ext_half = 0.13; // 0.26 m exterior wall
        let int_half = 0.09; // 0.18 m interior wall
        draw_box_m(
            &mut gray,
            2.0 - ext_half,
            2.0 - ext_half,
            10.0 + ext_half,
            2.0 + ext_half,
        );
        draw_box_m(
            &mut gray,
            2.0 - ext_half,
            8.0 - ext_half,
            10.0 + ext_half,
            8.0 + ext_half,
        );
        draw_box_m(
            &mut gray,
            2.0 - ext_half,
            2.0 - ext_half,
            2.0 + ext_half,
            8.0 + ext_half,
        );
        draw_box_m(
            &mut gray,
            10.0 - ext_half,
            2.0 - ext_half,
            10.0 + ext_half,
            8.0 + ext_half,
        );
        // Crossing interior walls
        draw_box_m(&mut gray, 6.0 - int_half, 2.0, 6.0 + int_half, 8.0);
        draw_box_m(&mut gray, 2.0, 5.0 - int_half, 10.0, 5.0 + int_half);

        let bundle = trace_grayscale_adaptive(&gray, Some(ppm), "png");
        assert_eq!(
            bundle.trace.walls.len(),
            6,
            "ppm={ppm}: expected 6 walls, got {}",
            bundle.trace.walls.len()
        );
        assert_eq!(
            bundle.trace.rooms.len(),
            4,
            "ppm={ppm}: expected 4 closed rooms, got {}",
            bundle.trace.rooms.len()
        );
    }
}

#[test]
fn v033_opening_derived_pose_and_serde_defaults() {
    use nimer_scan_cad::preprocess::GrayBuffer;
    use nimer_scan_cad::trace_grayscale_adaptive;

    let (w, h) = (1200u32, 800u32);
    let mut gray = GrayBuffer::new(w, h, vec![255u8; (w * h) as usize]).unwrap();
    let draw_line = |g: &mut GrayBuffer, x0: f64, y0: f64, x1: f64, y1: f64, half_t: i32| {
        let steps = ((x1 - x0).hypot(y1 - y0).ceil() as usize).max(1);
        for i in 0..=steps {
            let t = i as f64 / steps as f64;
            let cx = (x0 + (x1 - x0) * t).round() as i32;
            let cy = (y0 + (y1 - y0) * t).round() as i32;
            for dy in -half_t..=half_t {
                for dx in -half_t..=half_t {
                    let px = cx + dx;
                    let py = cy + dy;
                    if px >= 0 && px < w as i32 && py >= 0 && py < h as i32 {
                        g.set(px as u32, py as u32, 0);
                    }
                }
            }
        }
    };

    let ht = 7;
    // Outer rectangle with a single interior wall and a 90px door swing arc.
    draw_line(&mut gray, 100.0, 100.0, 1100.0, 100.0, ht);
    draw_line(&mut gray, 1100.0, 100.0, 1100.0, 700.0, ht);
    draw_line(&mut gray, 100.0, 700.0, 1100.0, 700.0, ht);
    draw_line(&mut gray, 100.0, 100.0, 100.0, 700.0, ht);
    // Partition wall with a door gap from y=340..430 and slightly tilted short stub.
    draw_line(&mut gray, 600.0, 100.0, 600.0, 340.0, ht);
    draw_line(&mut gray, 602.0, 430.0, 600.0, 465.0, ht);
    draw_line(&mut gray, 600.0, 465.0, 600.0, 700.0, ht);
    // Door leaf + quarter-circle swing arc (hinge at 600, 340).
    draw_line(&mut gray, 600.0, 340.0, 690.0, 340.0, 1);
    for deg in 0..=90 {
        let a = (deg as f64).to_radians();
        let px = 600.0 + 90.0 * a.cos();
        let py = 340.0 + 90.0 * a.sin();
        draw_line(&mut gray, px, py, px, py, 1);
    }

    let bundle = trace_grayscale_adaptive(&gray, Some(100.0), "png");
    assert!(!bundle.document.building.openings.is_empty());
    for op in &bundle.document.building.openings {
        let center = op
            .derived_center
            .expect("BuildingOpening must emit derived_center");
        let rot_deg = op
            .derived_rotation_deg
            .expect("BuildingOpening must emit derived_rotation_deg");
        assert!(center[0].is_finite() && center[1].is_finite());
        assert!(rot_deg.is_finite());
        assert_ne!(op.host, "unhosted", "door should host onto merged wall");

        // Backwards-compatible serde without derived_center / derived_rotation_deg.
        let mut json = serde_json::to_value(op).expect("serialize opening");
        let obj = json.as_object_mut().unwrap();
        obj.remove("derived_center");
        obj.remove("derived_rotation_deg");
        let decoded: nimer_scan_cad::types::BuildingOpening =
            serde_json::from_value(json).expect("deserialize legacy opening");
        assert!(decoded.derived_center.is_none());
        assert!(decoded.derived_rotation_deg.is_none());
    }
}
