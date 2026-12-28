# Contributing to `nimer-scan-cad`

Thank you for your interest in contributing to `nimer-scan-cad`! Because this engine is published under **Apache-2.0** and used in regulated architectural review workflows, every contribution must strictly adhere to the clean-room, dataset, branding, and testing rules below.

---

## 1. Clean-Room & Dataset Policy (Mandatory)

By opening a pull request or submitting a patch, you certify that:

1. **Original Apache-2.0 Work**: Your contribution is your own original work (or permissively licensed under MIT/Apache-2.0/BSD with preserved notices) and you have the right to license it under `Apache-2.0`.
2. **Zero GPL / AGPL Contamination**: You have **not** copied, translated, or derived code, data structures, or test expectations from any GPL, LGPL, or AGPL software (including `LibreDWG`, `libdxfrw`, `SolveSpace`, `PyMuPDF`, `Chili3D`, `xeokit`, or GPL CGAL modules).
3. **Zero Non-Commercial Dataset Weights or Fixtures**:
   - Public floor-plan datasets such as **`CubiCasa5K`** and **`ArchCAD`** carry non-commercial restrictions and are **strictly banned** — including pre-trained neural weights, distilled classifiers, tuned lookup tables, or sample images taken from them.
   - All calibration, training, and benchmark evaluation in this repository must use **100% self-generated synthetic plans** (`src/synthetic.rs`) or drawings explicitly created and licensed under `Apache-2.0` for this project.
4. **No Customer or Unlicensed Drawings**: Never commit real client architectural plans, permit sets, or scraped web drawings into `tests/` or anywhere in the repository.
5. **Factual Descriptions Only**: Describe technical capabilities factually. Do not use third-party product trademarks (`AutoCAD`, `TrustedDWG`, `SketchUp`, `Revit`) in crate names, titles, icons, or branding.

---

## 2. Architectural Safety Invariant

`nimer-scan-cad` traces raster images, which are inherently noisy and resolution-limited:
- Every traced element and measured `Val<T>` must preserve `source: "scan"` and `requires_user_confirmation: true`.
- Low-confidence detections (`Confidence::Low`) and unscaled traces must **always** output `usable_for_measurement: false` until confirmed by a human (`confirm_by_user`). Never weaken or bypass this gate.
- Unrecognized strokes must remain in `unclassified` / `A-UNCL-SCAN` rather than being dropped silently.

---

## 3. Pre-Submission Checks

Every pull request must pass all CI checks locally with zero warnings:

```bash
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test --all-targets
cargo build --release
./target/release/nimer-scan-cad benchmark --count 20
```
