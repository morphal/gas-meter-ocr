# Reader design

How one camera frame becomes a value with a confidence. The numbers here are the design's starting values; the
values in use are in `meter_ocr/config.py` and `meter_ocr/calibration/`. How the poller decides which readings to
publish is described in the [README](../README.md#how-a-value-is-accepted).

## Purpose and interface

The pipeline takes one camera frame of a Grand 6 gas meter, cuts the 7-segment LCD into individual digit images, classifies each digit and returns the reading with a confidence percentage. It must tolerate changes in camera angle and distance, and it uses an optional last-known value to narrow the answer.

The design assumes a server-side Python implementation (Python 3.11+, OpenCV, NumPy, ONNX Runtime), exposed as a library call and a CLI:

```
read_meter(image, reference_value=None, reference_age_s=None, debug_dir=None) -> Reading
```

| Input | Type | Required | Notes |
|---|---|---|---|
| image | file path, bytes or BGR array | yes | One camera frame. The LCD must be fully visible and at least 150 px wide (about 300 px in the sample frame). |
| reference_value | decimal, m³ | no | Last known good reading. The meter only counts up, so the result is searched at or above it. |
| reference_age_s | seconds | no | Time since the reference was read. Sets how far above the reference the result may be. |
| debug_dir | directory path | no | Where to save the rectified display, digit crops and overlay. |

Output (Reading, serialisable to JSON):

```json
{
  "status": "ok",
  "value": 7043.955,
  "value_text": "7043.955",
  "confidence_pct": 97.4,
  "reference_used": true,
  "locator": "contour",
  "digits": [
    {"pos": 0, "digit": "7", "p": 0.99, "pinned": true, "glare": false}
  ],
  "unconstrained_value": 7043.955,
  "artifacts": {"rectified": "rectified.png", "digits": ["digit_0.png"]}
}
```

`value` is null whenever status is not ok or low_confidence. `unconstrained_value` is the reading decoded without the reference, kept for diagnostics.

## Pipeline overview

Seven stages run in order; each has one input and one output, so each can be tested alone.

| # | Stage | Input | Output |
|---|---|---|---|
| 1 | Normalise | Raw frame | BGR working image, long side scaled to 960 px at most |
| 2 | Locate display | Working image | Four LCD corner points and the name of the locator that found them |
| 3 | Rectify | Corners | 352×112 grayscale canvas showing only the LCD glass, upright |
| 4 | Split | Canvas | N digit crops, 20×32 px grayscale (N = 7) |
| 5 | Classify | Digit crops | One probability vector per digit |
| 6 | Decode | Probabilities, optional reference | Value, confidence, status |
| 7 | Report | All of the above | JSON result and saved images |

Stage 1 also crops away anything that is not camera image (window borders, white padding) and rejects frames it cannot decode with status bad_input.

## Locate and rectify the display

The display is found fresh in every frame, because angle and distance may change; no fixed pixel coordinates are stored. Three locators run in order and the first whose result passes validation wins.

1. **Contour locator.** Find the white dial: the largest bright, low-saturation blob in the frame. Inside it, segment the LCD glass by its own colour (grey-green, darker than the dial, lighter than the strap) using a Lab colour range taken from a calibration frame. Close small holes, keep the largest component, and fit a quadrilateral (approxPolyDP, falling back to minAreaRect). Segment by glass colour, not by the dark outline: the black strap touches the lower edge of the LCD and would merge with an outline-based contour.
2. **Template locator.** Match ORB (or AKAZE) features against a stored reference photo of the dial in which the LCD corners are annotated. Estimate a homography with RANSAC, accept it at 15 or more inliers, and project the annotated corners into the frame. This relies on the printed dial text, so it still works when glare washes out the glass.
3. **Cached locator.** Reuse the corners from the last accepted frame. Accept only if the decode in stage 6 ends with status ok.

A candidate quadrilateral is valid when all of these hold:

- It is convex and its width is at least 150 px.
- Its rectified aspect ratio is between 2.3 and 3.3 (about 2.8 estimated from the sample frame; measure the real glass).
- After warping, the canvas has enough contrast: 95th minus 5th percentile of intensity is at least 40 grey levels.

Then rectify:

1. Refine each corner by fitting a line to each glass edge and intersecting neighbours.
2. Order corners top-left, top-right, bottom-right, bottom-left, assuming the display is within ±45° of upright. With allow_180 on, decode both orientations and keep the higher-scoring one.
3. Warp with getPerspectiveTransform and warpPerspective to a 352×112 canvas.
4. Convert to one channel. Use the colour channel with the highest digit-to-background contrast, chosen once during calibration; under the blue cast this is expected to be red or green, which needs checking on real frames.
5. Apply CLAHE (clip limit 2.0, 8×4 tiles). The classifier gets this grayscale canvas. A binarised copy (adaptive threshold) is made only for the geometry work in the split stage.
6. Mark glare: pixels above 250 before CLAHE. A digit cell with more than 25% glare pixels gets glare: true.

## Split digits

Digits are cut with a fitted uniform grid, not by connected components: the segments of one digit do not touch each other, and a "1" is much narrower than its cell.

1. **Nominal layout.** A calibration file gives the digit row as fractions of the canvas: left, right, top, bottom, digit count N and pitch. It excludes the "м³" label and any icons.
2. **De-shear.** The digits are slanted. Try shear angles from −15° to +15° in 1° steps on the binarised canvas and keep the one that maximises the variance of the column ink profile. Apply it to the grayscale canvas.
3. **Grid fit.** Search the grid offset (±5% of canvas width) and pitch (±8% of nominal) for the combination with the least ink in the gap columns between cells. N stays fixed.
4. **Crop.** Cut each cell with a 20% margin around the digit, resize to 20×32 px, and stretch intensity between the 2nd and 98th percentile of the crop.
5. **Decimal point.** Its position is fixed by configuration (decimals = 3), so it is never recognised. It falls in the gap between the fourth and fifth cells.

Saved images when debug_dir is set:

| File | Content |
|---|---|
| rectified.png | The 352×112 canvas after CLAHE |
| digit_0.png … digit_6.png | The 20×32 crops, left to right |
| overlay.png | Input frame with the LCD quadrilateral and cell grid drawn |
| result.json | The Reading |

Crops from results with confidence_pct of 99 or more are also copied to dataset/<digit>/, which builds the classifier's training set as the pipeline runs.

## Classify digits

The classifier is a swappable component with one contract: N crops in, N probability vectors out.

```
classify(crops: float32[N, 32, 20]) -> probs: float32[N, 12]
```

The 12 classes are the digits 0–9, blank (no segments lit) and other (half-updated digit, non-digit symbol, garbage). Each vector sums to 1, and every probability is floored at 0.0001 before logarithms are taken.

Two implementations share that contract:

| | A: segment sampler | B: small CNN |
|---|---|---|
| Use | Day one, and to auto-label data for B | Target implementation |
| Training | None | On your own crops |
| Method | Measure darkness of the seven segment regions, compare with the pattern of each class | 3 conv layers (16, 32, 32 filters, 3×3), global average pooling, dense 12 |
| Size | A lookup table | About 14k parameters, int8 ONNX |
| Weak point | Glare and blur | Needs a few hundred labelled crops per class |

For A, each segment score s_j is the mean darkness of its region relative to the cell background, scaled to 0–1. The logit of class k is −β · Σ_j |s_j − t_kj|, where t_kj is 1 if segment j is lit in class k, and a softmax turns logits into probabilities. other gets a fixed logit so it wins when no pattern fits.

For B, train with augmentation that matches the real variation: rotation ±5°, shear ±8°, shift ±2 px, scale ±10%, blur, brightness and contrast changes, and synthetic glare patches.

Both implementations must be calibrated with temperature scaling on a held-out set of labelled crops. The reported confidence is a product of these probabilities, so it is only meaningful as a percentage if they are calibrated.

## Assemble value and confidence

Decoding works on integers: the reading times 10^decimals, written as N digits, so 7043.955 is 7043955. For any candidate integer v, its score is S(v) = Σ_i log p_i(digit_i(v)), the log-probability that the seven crops show exactly v.

**Without a reference.** Take the most probable digit (0–9) in each position. Confidence is the product of those seven probabilities.

**With a reference R.**

1. Build the feasible range F = [R, R + D]. If reference_age_s is given, D = ceil(Qmax × age × 1.2) + 1 in display units; otherwise D = default_max_delta. Qmax is 6 m³/h, which is 100 display units per minute, so after 5 minutes D = 601.
2. Compute S(v) for every v in F and pick the highest, v*. Ties go to the lower value.
3. Confidence is the posterior of v* inside F: exp(S(v*)) divided by Σ exp(S(u)) over all u in F.
4. Mark a position as pinned when every value in F has the same digit there. With R = 7043.955 and D = 601, the first three digits are pinned to 7, 0 and 4.
5. Run the evidence guard. Pinned positions must give their pinned digit a probability of at least 0.02, unless the cell is flagged for glare. Free positions must give the chosen digit at least 0.30. A failure means the image contradicts the reference: return reference_conflict.

Pinning is what makes the reference useful: a high-order digit hidden by glare cannot be misread, because only one digit is possible there. The guard keeps a wrong or stale reference from forcing a wrong answer.

**Status from confidence.** ok at conf_accept (0.90) or above, otherwise low_confidence. confidence_pct is the confidence times 100, rounded to one decimal.

**Non-reading frames.** If two or more positions have other as their top class, or a non-leading position has blank, return not_a_reading without decoding. A leading blank counts as 0.

Reading several frames and accepting a value when two agree is left to the caller; this function handles one frame.

## Statuses and configuration

Every call returns exactly one status; only the first two carry a value.

| Status | Meaning | value |
|---|---|---|
| ok | Decoded, confidence at or above conf_accept | set |
| low_confidence | Decoded, confidence below conf_accept | set |
| reference_conflict | Image evidence contradicts the feasible range | null |
| not_a_reading | Display shows something other than the volume, or is mid-update | null |
| display_not_found | No locator produced a valid quadrilateral | null |
| bad_input | Image unreadable or too small | null |

All numbers below are starting values to tune on real frames, not measured optima.

| Parameter | Start value | Used in |
|---|---|---|
| n_digits | 7 | Split, decode |
| decimals | 3 | Decode |
| qmax_m3h | 6 | Decode |
| rate_safety | 1.2 | Decode |
| default_max_delta | 10 m³ | Decode, when reference age is unknown |
| conf_accept | 0.90 | Decode |
| pinned_floor / free_floor | 0.02 / 0.30 | Evidence guard |
| temperature | 1.0 until calibrated | Classify |
| canvas_size | 352×112 px | Rectify |
| aspect_range | 2.3–3.3 | Locate |
| min_lcd_width_px | 150 | Locate |
| min_inliers | 15 | Template locator |
| allow_180 | false | Rectify |
| shear_range_deg | ±15 | Split |
| crop_size / cell_margin | 20×32 px / 0.20 | Split |
| glare_level / glare_fraction | 250 / 0.25 | Rectify |

Calibration produces three files kept beside the config: the glass colour range, the annotated reference photo of the dial, and the nominal digit layout.

## Test plan and acceptance criteria

The figure that matters most is the false-accept rate: a wrong value returned with status ok. A missed frame costs nothing, because the next one is minutes away.

Test data:

- Real set: at least 300 hand-labelled frames across day and night lighting, including at least 30 taken after deliberately moving the camera.
- Synthetic set: the real frames warped with rotation up to ±25°, scale 0.6–1.4, perspective tilt up to 20°, Gaussian blur up to σ = 1.5, brightness ±30% and added glare patches.

Acceptance targets (goals for the implementation, not measured results):

| Metric | Target |
|---|---|
| Display located, when fully visible | ≥ 99% of frames |
| False accepts, with reference | ≤ 0.1% of frames |
| False accepts, without reference | ≤ 1% of frames |
| Frames ending in ok, with reference | ≥ 95% |
| Calibration: results with confidence_pct ≥ 90 that are correct | ≥ 90% |
| Run time per frame on one x86 core | ≤ 200 ms |

Unit tests on the decoder, using hand-made probability vectors:

- Carry across positions: reference 7043.998, image shows 7044.001.
- A pinned digit with flat probabilities (simulated glare) still decodes.
- A confident image below the reference returns reference_conflict.
- No reference: result equals the per-digit argmax.

Unit tests on geometry:

- Grid fit on a row of narrow digits (1111.111).
- A frame rotated 180° with allow_180 on.
- A frame with the LCD partly outside the image returns display_not_found.

Regression test: the sample frame returns 7043.955 both without a reference and with reference 7043.900.

## Caller contract

The poller follows these rules. They matter if you call `read_meter()` or `MeterReader` yourself.

- When you pass `reference_value`, also pass `reference_age_s`. The age sets the feasible window
  `[R, R + ceil(Qmax * age * 1.2) + 1]`. Without it the window is 10 m³ wide, and fewer frames end in `ok`.
- The reference must be correct. With an age, every digit above the window is taken from the reference. If glare hides
  such a digit, the reader cannot check it and may return `ok` for a value built on a wrong reference.
- On `reference_conflict`, drop the reference and establish a new one from two `ok` readings that agree.
- Store only `ok` readings as references, and publish a value only after two frames agree.
- Use one `MeterReader` per thread; it holds a corner cache.

## Known limits

- **Glare on part of a digit.** A bright spot or streak that hides one segment can turn a digit into another one
  (9 into 5, 8 into 0) with high confidence. On synthetic frames where every frame has such a spot, 0.01 % of
  readings with a fresh reference and 0.6 % of readings without a reference were wrong but `ok`. The two-frame rule
  covers glare that moves or flickers, not a reflection that stays on the digit. The two `xfail` tests record this.
- **A wrong reference plus glare.** With glare over a high digit and a wrong reference, up to 6.4 % of synthetic readings
  were wrong but `ok`. The next frame without glare on that digit reports `reference_conflict`.
- **Contour locator alone.** The contour and template locators check each other. If `locators` contains only
  `contour`, a badly framed display can pass unnoticed.
- **Strong blur.** The leading 7 can be read as 3 when there is no reference.

## Sources

- AI-on-the-edge-device documentation: 20 % margin around each digit and the 20×32 px digit size.
- Grand 6TK passport: the display periodically shows the gas temperature.
