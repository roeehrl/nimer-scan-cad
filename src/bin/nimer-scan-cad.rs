// Copyright 2026 Nimer Contributors
// SPDX-License-Identifier: Apache-2.0

//! CLI binary for `nimer-scan-cad`.
//!
//! Subcommands:
//! - `trace <image> [--px-per-meter <val>] [--out <doc.json>] [--report <report.json>] [--trace-out <trace.json>] [--no-deskew]`
//! - `benchmark [--count <N>] [--json]`
//! - `generate-synthetic [--seed <N>] --out <image.png> [--gt <gt.json>]`

use nimer_scan_cad::preprocess::GrayBuffer;
use nimer_scan_cad::synthetic::{generate_synthetic_plan, run_synthetic_benchmark};
use nimer_scan_cad::types::ENGINE_VERSION;
use nimer_scan_cad::{PipelineConfig, adaptive_config_for_image, trace_grayscale};
use std::env;
use std::fs;
use std::process;

fn print_usage() {
    eprintln!(
        "nimer-scan-cad {ENGINE_VERSION} — Clean-room architectural raster scan plan tracer & recognizer

USAGE:
  nimer-scan-cad trace <image> [--px-per-meter <val>] [--ortho-snap-deg <val>] [--dp-epsilon-px <val>] [--fixed-config] [--out <doc.json>] [--report <report.json>] [--trace-out <trace.json>] [--no-deskew] [--json]
  nimer-scan-cad benchmark [--count <N>] [--json]
  nimer-scan-cad generate-synthetic [--seed <N>] --out <plan.png> [--gt <ground_truth.json>]
  nimer-scan-cad --version | --help"
    );
}

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        print_usage();
        return Err("missing subcommand".to_string());
    }

    match args[0].as_str() {
        "--help" | "-h" | "help" => {
            print_usage();
            Ok(())
        }
        "--version" | "-V" | "version" => {
            println!("nimer-scan-cad {ENGINE_VERSION}");
            Ok(())
        }
        "trace" => {
            let mut image_path: Option<String> = None;
            let mut px_per_meter: Option<f64> = None;
            let mut out_doc: Option<String> = None;
            let mut out_report: Option<String> = None;
            let mut out_trace: Option<String> = None;
            let mut stdout_json = false;
            let mut no_deskew = false;
            let mut fixed_config = false;
            let mut ortho_snap_override: Option<f64> = None;
            let mut dp_epsilon_override: Option<f64> = None;

            let mut i = 1usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--px-per-meter" => {
                        i += 1;
                        let val_str = args
                            .get(i)
                            .ok_or_else(|| "--px-per-meter requires a numeric value".to_string())?;
                        let val: f64 = val_str
                            .parse()
                            .map_err(|_| format!("invalid --px-per-meter value: {val_str}"))?;
                        px_per_meter = Some(val);
                    }
                    "--ortho-snap-deg" => {
                        i += 1;
                        let val_str = args.get(i).ok_or_else(|| {
                            "--ortho-snap-deg requires a numeric value".to_string()
                        })?;
                        let val: f64 = val_str
                            .parse()
                            .map_err(|_| format!("invalid --ortho-snap-deg value: {val_str}"))?;
                        ortho_snap_override = Some(val);
                    }
                    "--dp-epsilon-px" => {
                        i += 1;
                        let val_str = args.get(i).ok_or_else(|| {
                            "--dp-epsilon-px requires a numeric value".to_string()
                        })?;
                        let val: f64 = val_str
                            .parse()
                            .map_err(|_| format!("invalid --dp-epsilon-px value: {val_str}"))?;
                        dp_epsilon_override = Some(val);
                    }
                    "--fixed-config" => {
                        fixed_config = true;
                    }
                    "--out" => {
                        i += 1;
                        out_doc = Some(
                            args.get(i)
                                .ok_or_else(|| "--out requires a file path".to_string())?
                                .clone(),
                        );
                    }
                    "--report" => {
                        i += 1;
                        out_report = Some(
                            args.get(i)
                                .ok_or_else(|| "--report requires a file path".to_string())?
                                .clone(),
                        );
                    }
                    "--trace-out" => {
                        i += 1;
                        out_trace = Some(
                            args.get(i)
                                .ok_or_else(|| "--trace-out requires a file path".to_string())?
                                .clone(),
                        );
                    }
                    "--no-deskew" => {
                        no_deskew = true;
                    }
                    "--json" => {
                        stdout_json = true;
                    }
                    "--help" | "-h" => {
                        print_usage();
                        return Ok(());
                    }
                    arg if arg.starts_with('-') => {
                        return Err(format!("unknown option for `trace`: {arg}"));
                    }
                    positional => {
                        if image_path.is_some() {
                            return Err(format!("unexpected extra argument: {positional}"));
                        }
                        image_path = Some(positional.to_string());
                    }
                }
                i += 1;
            }

            let img = image_path.ok_or_else(|| "missing <image> path for `trace`".to_string())?;
            if let Some(s) = px_per_meter
                && (!s.is_finite() || s <= 0.0)
            {
                return Err(format!("invalid --px-per-meter value: {s}"));
            }
            let (gray, fmt) =
                GrayBuffer::from_path(&img).map_err(|e| format!("failed to trace `{img}`: {e}"))?;
            let mut config = if fixed_config {
                PipelineConfig::default()
            } else {
                adaptive_config_for_image(gray.width, gray.height, px_per_meter)
            };
            if no_deskew {
                config.preprocess.enable_deskew = false;
            }
            if let Some(val) = ortho_snap_override {
                config.vectorize.ortho_snap_tolerance_deg = val;
            }
            if let Some(val) = dp_epsilon_override {
                config.vectorize.douglas_peucker_epsilon_px = val;
            }
            let bundle = trace_grayscale(&gray, px_per_meter, &fmt, &config);

            if let Some(doc_path) = &out_doc {
                let json = serde_json::to_string_pretty(&bundle.document)
                    .map_err(|e| format!("serialize document failed: {e}"))?;
                fs::write(doc_path, json)
                    .map_err(|e| format!("failed to write `{doc_path}`: {e}"))?;
            }

            if let Some(rep_path) = &out_report {
                let json = serde_json::to_string_pretty(&bundle.report)
                    .map_err(|e| format!("serialize report failed: {e}"))?;
                fs::write(rep_path, json)
                    .map_err(|e| format!("failed to write `{rep_path}`: {e}"))?;
            }

            if let Some(tr_path) = &out_trace {
                let json = serde_json::to_string_pretty(&bundle.trace)
                    .map_err(|e| format!("serialize trace failed: {e}"))?;
                fs::write(tr_path, json)
                    .map_err(|e| format!("failed to write `{tr_path}`: {e}"))?;
            }

            if stdout_json || (out_doc.is_none() && out_report.is_none() && out_trace.is_none()) {
                let json = serde_json::to_string_pretty(&bundle)
                    .map_err(|e| format!("serialize bundle failed: {e}"))?;
                println!("{json}");
            } else {
                println!(
                    "Traced `{img}` (skew={:.2} deg): {} walls, {} doors, {} windows, {} stairs, {} rooms",
                    bundle.trace.preprocess.detected_skew_deg,
                    bundle.trace.walls.len(),
                    bundle.trace.doors.len(),
                    bundle.trace.windows.len(),
                    bundle.trace.stairs.len(),
                    bundle.trace.rooms.len()
                );
            }
            Ok(())
        }
        "benchmark" => {
            let mut count = 20usize;
            let mut json_mode = false;
            let mut i = 1usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--count" => {
                        i += 1;
                        let val_str = args
                            .get(i)
                            .ok_or_else(|| "--count requires an integer".to_string())?;
                        count = val_str
                            .parse()
                            .map_err(|_| format!("invalid --count integer: {val_str}"))?;
                    }
                    "--json" => {
                        json_mode = true;
                    }
                    "--help" | "-h" => {
                        print_usage();
                        return Ok(());
                    }
                    other => {
                        return Err(format!("unknown option for `benchmark`: {other}"));
                    }
                }
                i += 1;
            }

            let summary = run_synthetic_benchmark(count, &PipelineConfig::default());
            if json_mode {
                let json = serde_json::to_string_pretty(&summary)
                    .map_err(|e| format!("serialize benchmark failed: {e}"))?;
                println!("{json}");
            } else {
                println!(
                    "Synthetic Benchmark ({} plans):
  Deskew MAE:   {:.3} deg (max {:.3} deg)
  Walls:        P={:.3}  R={:.3}  F1={:.3}  (thickness MAE={:.2}px)
  Doors:        P={:.3}  R={:.3}  F1={:.3}  (width MAE={:.2}px)
  Windows:      P={:.3}  R={:.3}  F1={:.3}
  Stairs:       P={:.3}  R={:.3}  F1={:.3}
  Rooms:        P={:.3}  R={:.3}  F1={:.3}  (area rel err={:.2}%)
  Safety audit: {} violations",
                    summary.plan_count,
                    summary.mean_deskew_error_deg,
                    summary.max_deskew_error_deg,
                    summary.walls.precision,
                    summary.walls.recall,
                    summary.walls.f1,
                    summary.mean_wall_thickness_mae_px,
                    summary.doors.precision,
                    summary.doors.recall,
                    summary.doors.f1,
                    summary.mean_door_width_mae_px,
                    summary.windows.precision,
                    summary.windows.recall,
                    summary.windows.f1,
                    summary.stairs.precision,
                    summary.stairs.recall,
                    summary.stairs.f1,
                    summary.rooms.precision,
                    summary.rooms.recall,
                    summary.rooms.f1,
                    summary.mean_room_area_rel_error * 100.0,
                    summary.safety_rule_violations,
                );
            }
            Ok(())
        }
        "generate-synthetic" => {
            let mut seed = 0u64;
            let mut out_png: Option<String> = None;
            let mut out_gt: Option<String> = None;
            let mut i = 1usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--seed" => {
                        i += 1;
                        let val_str = args
                            .get(i)
                            .ok_or_else(|| "--seed requires an integer".to_string())?;
                        seed = val_str
                            .parse()
                            .map_err(|_| format!("invalid --seed: {val_str}"))?;
                    }
                    "--out" => {
                        i += 1;
                        out_png = Some(
                            args.get(i)
                                .ok_or_else(|| "--out requires a PNG path".to_string())?
                                .clone(),
                        );
                    }
                    "--gt" => {
                        i += 1;
                        out_gt = Some(
                            args.get(i)
                                .ok_or_else(|| "--gt requires a JSON path".to_string())?
                                .clone(),
                        );
                    }
                    other => {
                        return Err(format!("unknown option for `generate-synthetic`: {other}"));
                    }
                }
                i += 1;
            }
            let png_path = out_png.ok_or_else(|| "--out <plan.png> is required".to_string())?;
            let sample = generate_synthetic_plan(seed, None);
            let png_bytes = sample
                .image
                .to_png_bytes()
                .map_err(|e| format!("PNG encode failed: {e}"))?;
            fs::write(&png_path, png_bytes)
                .map_err(|e| format!("failed to write `{png_path}`: {e}"))?;
            if let Some(gt_path) = out_gt {
                let json = serde_json::to_string_pretty(&sample.ground_truth)
                    .map_err(|e| format!("serialize ground truth failed: {e}"))?;
                fs::write(&gt_path, json)
                    .map_err(|e| format!("failed to write `{gt_path}`: {e}"))?;
            }
            Ok(())
        }
        other => Err(format!("unknown subcommand `{other}`")),
    }
}

fn main() {
    if let Err(err) = run() {
        eprintln!("error: {err}");
        process::exit(1);
    }
}
