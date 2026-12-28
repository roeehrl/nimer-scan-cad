// Copyright 2026 Nimer Contributors
// SPDX-License-Identifier: Apache-2.0

//! `nimer-scan-cad` — Clean-room architectural raster scan plan tracer,
//! skeletonizer, parallel wall pairer, and door/window/stair/room recognizer.
//!
//! ## Clean-Room & Dataset Policy
//! - 100% Apache-2.0 clean-room Rust using deterministic geometric computer vision
//!   and configurable feature-scoring classifiers calibrated solely on our own
//!   synthetically generated architectural floor plans (`synthetic.rs`).
//! - Zero non-commercial dataset weights (`CubiCasa5K`, `ArchCAD`) and zero GPL code.
//!
//! ## Safety Rule
//! Every traced element and measurement carries `source: "scan"`, calibrated
//! `Confidence` (`high | medium | low`), and `requires_user_confirmation: true`.
//! Low-confidence detections NEVER become usable measurements (`usable_for_measurement: false`)
//! until explicitly confirmed by a person.

pub mod preprocess;
pub mod recognize;
pub mod synthetic;
pub mod types;
pub mod vectorize;

use preprocess::{GrayBuffer, PreprocessConfig, ScanError, preprocess_raster};
use recognize::{RecognitionConfig, recognize_plan};
use serde::{Deserialize, Serialize};
use std::path::Path;
use types::ScanTraceBundle;
use vectorize::{VectorizeConfig, vectorize_mask};

/// Top-level end-to-end configuration for `nimer-scan-cad`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PipelineConfig {
    pub preprocess: PreprocessConfig,
    pub vectorize: VectorizeConfig,
    pub recognize: RecognitionConfig,
}

/// Traces an in-memory `GrayBuffer` into a `ScanTraceBundle` (`ScanTraceResult`,
/// `CanonicalDocument`, and `FileReport`).
///
/// If `px_per_meter` is `None`, pixel-to-meter conversion defaults to `100.0` for
/// geometric ratios while `scale_user_provided` is recorded as `false` and every
/// measurement is flagged `usable_for_measurement: false` until confirmed.
pub fn trace_grayscale(
    gray: &GrayBuffer,
    px_per_meter: Option<f64>,
    format_name: &str,
    config: &PipelineConfig,
) -> ScanTraceBundle {
    let (ppm, scale_user_provided) = match px_per_meter {
        Some(s) if s.is_finite() && s > 0.0 => (s, true),
        _ => (100.0, false),
    };
    let pre = preprocess_raster(gray, &config.preprocess);
    let vec_out = vectorize_mask(&pre.binary, &config.vectorize);
    recognize_plan(
        &pre,
        &vec_out,
        ppm,
        scale_user_provided,
        format_name,
        "Model",
        &config.recognize,
    )
}

/// Decodes and traces an encoded PNG, JPEG, or TIFF byte buffer.
pub fn trace_image_bytes(
    bytes: &[u8],
    px_per_meter: Option<f64>,
    config: &PipelineConfig,
) -> Result<ScanTraceBundle, ScanError> {
    if let Some(s) = px_per_meter
        && (!s.is_finite() || s <= 0.0)
    {
        return Err(ScanError::InvalidScale(s));
    }
    let (gray, fmt) = GrayBuffer::from_encoded_bytes(bytes)?;
    Ok(trace_grayscale(&gray, px_per_meter, &fmt, config))
}

/// Reads and traces a PNG, JPEG, or TIFF raster image from disk.
pub fn trace_image_path(
    path: impl AsRef<Path>,
    px_per_meter: Option<f64>,
    config: &PipelineConfig,
) -> Result<ScanTraceBundle, ScanError> {
    if let Some(s) = px_per_meter
        && (!s.is_finite() || s <= 0.0)
    {
        return Err(ScanError::InvalidScale(s));
    }
    let (gray, fmt) = GrayBuffer::from_path(path)?;
    Ok(trace_grayscale(&gray, px_per_meter, &fmt, config))
}
