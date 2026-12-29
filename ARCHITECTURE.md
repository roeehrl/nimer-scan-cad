# Architecture of `nimer-scan-cad`

`nimer-scan-cad` is a deterministic, memory-safe Rust computer-vision engine that traces raster floor plan images into candidate 2D/BIM elements with calibrated confidence scores. It is designed to execute inside an isolated subprocess or worker without GPU dependencies, network access, or third-party neural weights.

---

## 1. Module Layout

| File | Responsibility |
| --- | --- |
| `src/types.rs` | Shared interchange types (`Point2`, `ArcGeom`, `Curve2`, `Confidence`, `Val<T>`, `ScanTraceResult`, `CanonicalDocument`, `FileReport`, `ScanTraceBundle`) and human-confirmation safety gates. |
| `src/preprocess.rs` | Format decoding (`PNG`/`JPEG`/`TIFF`/raw luma), blueprint dark-background inversion, summed-area-table local adaptive thresholding (Sauvola & Bradley-Roth), projection-profile sharpness deskewing, and morphological denoising. |
| `src/vectorize.rs` | Exact 2D Euclidean Distance Transform (Felzenszwalb & Huttenlocher), Zhang-Suen and Guo-Hall 1-px topological thinning, junction graph extraction, EDT-ball spur pruning, thickness-transition & sharp-corner chain splitting, Pratt & Kåsa circle/arc fitting, Douglas-Peucker simplification, and Manhattan axis snapping. |
| `src/recognize.rs` | Collinear segment consolidation, stair ladder + stringer + direction-arrow recognition, solid/double-line/hatched wall extraction & multi-interval opposite-stroke pairing, window glazing cluster + raster cross-section verification, door swing-arc + leaf + gap recognition, L/T/X corner healing, and wall-sealed room connected components. |
| `src/synthetic.rs` | Deterministic `SplitMix64` parametric floor-plan renderer, realistic scanner degradation simulator (uneven illumination, skew, paper grain, salt-and-pepper noise, dark blueprints), and precision/recall/MAE/safety evaluator. |
| `src/bin/nimer-scan-cad.rs` | Standalone CLI (`trace`, `benchmark`, `generate-synthetic`) for isolated server subprocess invocation and benchmarking. |

---

## 2. Algorithms in Detail

### 2.1 Local Adaptive Thresholding (`O(W · H)`)
Real architectural scans exhibit uneven flatbed shadows, camera vignetting, or cyanotype dark backgrounds:
- **Blueprint Detection**: Computes the exact 256-bin median luminance. If median luma `< 110`, luminance is inverted (`255 - I`) before thresholding and flagged in `PreprocessMetrics.inverted_blueprint`.
- **Integral Images**: Builds first-moment (`sum`) and second-moment (`sum_sq`) 64-bit summed-area tables in a single pass, enabling exact local window mean $\mu$ and standard deviation $\sigma$ queries in $O(1)$ regardless of window radius.
- **Sauvola Threshold**:
  $$T(x, y) = \mu(x, y)\left(1 + k\left(\frac{\sigma(x, y)}{R} - 1\right)\right) - \delta_{\text{floor}}$$
  The contrast floor $\delta_{\text{floor}}$ prevents background paper grain in wide uniform regions ($\sigma \approx 0$) from crossing threshold while keeping faint thin pencil/ink lines sharp.

### 2.2 Scanner Skew Estimation & Grayscale Deskewing
Rotating a binary mask with nearest-neighbor sampling introduces periodic 1-pixel staircase steps along straight walls, which corrupts skeletonization and angle measurement. Instead:
1. An initial adaptive threshold + speckle pass extracts foreground sample coordinates $(x_i, y_i)$.
2. **Projection-Profile Sharpness Maximization**: Foreground coordinates are projected onto rotated orthogonal axes $u(\theta), v(\theta)$ using linear (tent-kernel) splatting across adjacent histogram bins so the objective
   $$S(\theta) = \sum_b (H_\theta[b+1] - H_\theta[b])^2 + \sum_b (V_\theta[b+1] - V_\theta[b])^2$$
   is smooth and differentiable. A coarse scan ($0.25^\circ$ steps over $[-\theta_{\max}, +\theta_{\max}]$), fine scan ($0.02^\circ$ steps around top 3 peaks), and 3-point parabolic interpolation recover the skew angle to $< 0.01^\circ$ accuracy.
3. The **continuous greyscale buffer** is rotated by $-\hat{\theta}$ with **bilinear interpolation**, and final adaptive thresholding + denoising run on the deskewed greyscale buffer.

### 2.3 Thin-Line-Safe Morphological Denoising
Standard $3 \times 3$ square morphological opening erases 1-pixel-thin door swing arcs and window glazing lines, while $3 \times 3$ dilation merges adjacent parallel glazing lines separated by 2 pixels. `preprocess.rs` provides both general mathematical morphology (`binary_erode`, `binary_dilate`, `morphological_open`, `morphological_close`) and a thin-line-preserving salt-and-pepper filter (`remove_salt_and_pepper`):
- **Area Opening** removes 8-connected foreground pepper components smaller than `min_component_pixels` (`6 px`), leaving thin curves of length $\ge 6\text{ px}$ untouched.
- **Constrained Interior Closing** fills white salt pinholes surrounded by $\ge 6$ foreground 8-neighbors, repairing interior ink voids without bridging parallel 2-pixel glazing channels.

### 2.4 Exact Distance Transform, Thinning & Blunt-Cap Spur Pruning
1. **Exact 2D EDT**: Implements Felzenszwalb & Huttenlocher's separable lower-envelope-of-parabolas transform with virtual out-of-frame background sentinels in $O(W \cdot H)$ time. Local stroke thickness along any medial ridge is $2 r_{\text{EDT}} - 1$, cross-checked by perpendicular binary-mask chord ray-casting.
2. **1-Pixel Thinning**: Supports both **Zhang-Suen** and **Guo-Hall** two-subiteration thinning followed by sequential m-connectivity staircase removal (deleting redundant 90° 3-pixel elbows strictly when the 8-connectivity Rutovitz/Kong-Rosenfeld crossing number $C(P) = 1$). Every curve interior pixel is guaranteed exact 8-degree `2`.
3. **Medial-Axis Fishtail Spur Pruning**: A solid rectangular wall of thickness $T$ thinned to its medial axis naturally forms two $45^\circ$ corner spurs of length $\approx \frac{T}{\sqrt{2}}$ at each blunt end. Leaf branches incident to a junction $J$ with arc-length $\le \max(L_{\min}, 1.75 \cdot r_{\text{EDT}}(J))$ lie within the parent stroke's end disk and are pruned iteratively; former junctions reduced to degree 2 are collapsed back into smooth continuous chains, and free thick-ridge tips are marched forward to their true foreground cap boundary.

### 2.5 Regime/Corner Splitting & Pratt Algebraic Circle Fitting
On architectural plans, a straight door leaf meets its quarter-circle swing arc at a **degree-2 sharp $90^\circ$ corner**, and a thick solid wall ridge can flow directly into a thin central window glazing line at $0^\circ$ turn angle.
- **Thickness-Regime Splitting** separates thick solid wall ridges ($2r - 1 \ge 5\text{ px}$) from thin symbol strokes ($< 5\text{ px}$) before polyline/arc fitting.
- **Sliding-Chord Corner Splitting** splits degree-2 chains at local turning-angle peaks $\ge 42^\circ$.
- **Pratt Circle Fit + Gauss-Newton Refinement**: Unlike Kåsa's method (which underestimates radius on $90^\circ$ arcs), Pratt's gradient-constrained algebraic fit solves the depressed quartic characteristic polynomial $A_0 + A_1 \eta + A_2 \eta^2 + 4\eta^4 = 0$ via Newton-Raphson from $\eta = 0$, followed by 3 iterations of 3×3 Gauss-Newton geometric radial residual minimization. Chains with monotonic angular progression, sweep $\in [35^\circ, 360^\circ]$, sufficient sagitta, and low radial RMS error become `VectorArc`s; all other chains are simplified with Ramer-Douglas-Peucker into `VectorSegment`s and snapped to orthogonal axes within `ortho_snap_tolerance_deg`.

### 2.6 Architectural Element Recognition & Topology Healing
1. **Stairs**: Detects maximal equidistant sequences of $\ge 4$ parallel thin tread segments (`CV <= 0.28`) bounded on left and right by stringer lines/ink, plus optional central walking-line direction arrow chevrons.
2. **Walls (Solid, Double-Line Hollow, Hatched)**:
   - Thick single ridges (`thickness >= 5.2 px`, aspect ratio `length >= 1.75 * thickness`) form `SolidFilled` walls.
   - Multi-interval opposite-stroke pairing pairs thin parallel faces across non-overlapping longitudinal intervals `[ov_min, ov_max]`, classifying walls with interior diagonal strokes ($18^\circ\text{–}78^\circ$) as `Hatched` and clear-core pairs as `DoubleLine`.
3. **Windows**: Hybrid vector + raster cross-section verification detects triple/quadruple thin parallel glazing lines both across collinear wall gaps and embedded inside continuous double-line walls.
4. **Doors**: Matches quarter-circle `VectorArc`s ($R \in [15, 200]\text{ px}$, sweep $\approx 90^\circ$) with straight door leaf segments from arc center (hinge) to one arc endpoint (open tip) and collinear host-wall gaps to the opposite arc endpoint (latch), determining exact `CounterClockwise` vs `Clockwise` swing direction.
5. **Host-Wall Bridging & L/T/X Corner Healing**: Collinear wall spans split by recognized doors, windows, or T-junctions are consolidated into continuous architectural host walls (computing each opening's exact meter `offset` from `wall.start`), and non-parallel wall intersections are healed into typed `L`, `T`, and `X` `WallJoin`s.
6. **Closed Rooms**: Healed walls and openings are rasterized onto a watertight barrier grid; exterior space is flooded from image borders, and interior 4-connected components yield room areas (`m²`), Moore-neighbor boundary polygons, and bounding wall ID lists.

---

## 3. Safety & Provenance Contract

Every `Val<T>` and `Traced*` struct enforces:
- `source == "scan"`
- `requires_user_confirmation == true` (until `confirm_by_user(user_id, timestamp)` is invoked)
- `usable_for_measurement == (scale_user_provided && confidence != Confidence::Low) || confirmed.is_some()`

Unconfirmed low-confidence detections and unscaled pixel traces can never enter downstream compliance or dimension checks silently.
