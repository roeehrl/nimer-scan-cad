# `nimer-scan-cad`

**Clean-room architectural raster scan plan tracer, skeletonizer, wall pairer, and door/window/stair/room recognizer in Rust.**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

`nimer-scan-cad` converts scanned or photographed 2D architectural floor plans (`PNG`, `JPEG`, `TIFF`, or raw greyscale buffers, including cyanotype dark-background blueprints) into structured vector geometry, recognized building elements (`TracedWall`, `TracedDoor`, `TracedWindow`, `TracedStair`, `TracedRoom`), a canonical CAD/BIM draft document (`CanonicalDocument`), and a bilingual Hebrew/English `FileReport`.

---

## Core Safety & Clean-Room Principles

1. **100% Clean-Room Apache-2.0 Implementation**:
   - Built solely from published computer-vision literature and permissive Rust crates (`image`, `serde`, `serde_json`).
   - **Zero non-commercial dataset weights**: No weights or data derived from non-commercial floor-plan datasets (such as `CubiCasa5K` or `ArchCAD`) and zero GPL/AGPL code are used anywhere in this repository. Feature-scoring classifiers and calibration thresholds are tuned and evaluated exclusively on `nimer-scan-cad`'s built-in parametric synthetic raster plan generator (`src/synthetic.rs`).
2. **Mandatory Human Confirmation & Calibrated Confidence Gating**:
   - Every traced element and dimensional value (`Val<T>`) carries `source: "scan"`, a calibrated confidence tier (`high | medium | low`) with explainable geometric feature `reasons`, and `requires_user_confirmation: true`.
   - **Low-confidence detections NEVER become measurements**: any item classified as `low` confidence (or traced without a user-provided `px_per_meter` scale) is strictly flagged `usable_for_measurement: false` until explicitly confirmed by a person (`confirm_by_user`).
3. **Nothing Disappears Silently**:
   - Strokes and arcs that are not paired into architectural walls or symbols are preserved in `ScanTraceResult.unclassified` and on layer `A-UNCL-SCAN` in `CanonicalDocument.drafting`, and accounted for in `FileReport`.

---

## Pipeline Architecture

```text
  PNG / JPEG / TIFF / Greyscale Buffer
                  │
                  ▼
  ┌────────────────────────────────────────────────────────┐
  │ 1. Preprocess & Deskew (`src/preprocess.rs`)           │
  │  • Auto-detect & invert dark-background blueprints     │
  │  • Integral-image Sauvola / Bradley local threshold    │
  │  • Projection-profile sharpness maximization deskew    │
  │  • Bilinear grayscale rotation + thin-line-safe        │
  │    morphological salt-and-pepper noise removal         │
  └────────────────────────────────────────────────────────┘
                  │
                  ▼
  ┌────────────────────────────────────────────────────────┐
  │ 2. Distance Transform & Vectorize (`src/vectorize.rs`) │
  │  • Exact O(W·H) 2D Euclidean Distance Transform (EDT)  │
  │  • Zhang-Suen & Guo-Hall 1-px topological thinning     │
  │  • Junction graph + EDT-ball blunt-cap spur pruning    │
  │  • Thickness-regime & sharp-corner chain splitting     │
  │  • Pratt / Kåsa circle-arc fit + Gauss-Newton refine   │
  │  • Douglas-Peucker polylines + orthogonal axis snap    │
  └────────────────────────────────────────────────────────┘
                  │
                  ▼
  ┌────────────────────────────────────────────────────────┐
  │ 3. Architectural Recognizer (`src/recognize.rs`)       │
  │  • Parallel wall pairing (solid, double-line, hatched) │
  │  • Stairs (>= 4 equidistant treads, stringers, arrow)  │
  │  • Windows (3–4 thin parallel glazing lines + profile) │
  │  • Doors (quarter-circle swing arc + leaf + wall gap)  │
  │  • Opening-bridged host walls & L / T / X corner heal  │
  │  • Closed Room regions via sealed-mask components      │
  └────────────────────────────────────────────────────────┘
                  │
                  ▼
  ScanTraceResult  +  CanonicalDocument (JSON)  +  FileReport (JSON)
```

---

## Installation & CLI Usage

Build the optimized release CLI:

```bash
cargo build --release
```

### 1. Trace an Architectural Raster Scan

```bash
./target/release/nimer-scan-cad trace plan.png \
  --px-per-meter 50.0 \
  --out canonical_doc.json \
  --report file_report.json \
  --trace-out scan_trace.json
```

### 2. Run the Clean-Room Synthetic Benchmark Suite

Evaluates deskew accuracy, precision/recall/F1 across solid, double-line, and hatched walls, doors, windows, stairs, and rooms, dimensional MAE, and provenance-gating invariants on 20 degraded synthetic scans (uneven lighting gradient, scanner skew, salt-and-pepper noise, and dark blueprints):

```bash
./target/release/nimer-scan-cad benchmark --count 20
./target/release/nimer-scan-cad benchmark --count 20 --json
```

Typical release benchmark output on 20 degraded synthetic plans:

| Metric | Result |
| --- | --- |
| Scanner Deskew MAE | `0.001°` (max `0.003°`) |
| Doors (`F1`) | `1.000` (`P = 1.000, R = 1.000`) |
| Stairs (`F1`) | `1.000` (`P = 1.000, R = 1.000`) |
| Rooms (`F1`) | `0.947` (`P = 1.000, R = 0.900`, area error `1.96%`) |
| Walls (`F1`) | `0.889` (thickness MAE `0.86 px`) |
| Windows (`F1`) | `0.866` (`R = 0.917`) |
| Safety Rule Violations | `0` |

### 3. Generate a Synthetic Raster Floor Plan & Ground Truth

```bash
./target/release/nimer-scan-cad generate-synthetic \
  --seed 0 \
  --out synthetic_plan.png \
  --gt ground_truth.json
```

---

## Rust Library Usage

```rust
use nimer_scan_cad::{PipelineConfig, trace_image_path};
use nimer_scan_cad::types::Confidence;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let config = PipelineConfig::default();
    let bundle = trace_image_path("plan.png", Some(50.0), &config)?;

    for wall in &bundle.trace.walls {
        assert!(wall.requires_user_confirmation);
        if wall.confidence == Confidence::Low {
            assert!(!wall.usable_for_measurement);
        }
        println!(
            "{} ({:?}): {:.2}m long, {:.3}m thick [confidence: {:?}]",
            wall.label,
            wall.fill_style,
            wall.length_m.value,
            wall.thickness_m.value,
            wall.confidence,
        );
    }
    Ok(())
}
```

---

## Safety & Warranty Notice

This software is provided **"AS IS"** without warranty of any kind ([DISCLAIMER.md](./DISCLAIMER.md)). It is not licensed architectural, structural, fire-safety, shelter, or building-code compliance software; outputs must not be used for construction, permitting, or life-safety decisions without independent verification by a licensed professional. Always keep backups of original files and verify outputs in your target software.

---

## License

Licensed under the [Apache License, Version 2.0](LICENSE) and [NOTICE](NOTICE).
