# Mean tangential velocity along offset contours

This exploratory check uses the frozen S1 statistics and corrections. It changes the observable and the sampling locations. It reuses the reference fields and conditions. Variation with the sampling offset measures sensitivity to location, and cannot establish mesh convergence or generalization to a new flow. The acquisition method and decision rule were recorded in DESIGN_WALL.md before running the contour calculation. The 1h wet-stencil check was added after inspecting the primary results.

## Reproduction

Put wall_trace.py, wall_check.py and wall_wet.py in the same folder as S1 analysis.py, budget.py and data/. Run these commands in order from the S1 folder with the same dependencies as the other numerical experiments.

    python3 -B wall_trace.py
    python3 -B wall_check.py
    python3 -B wall_wet.py

For a different layout use the options --source PATH_TO_S1 --out OUTPUT_FOLDER with each script. The checking scripts read tables from the output folder created by wall_trace.py. The first script alone computes all principal quantities. The default output is wall_results/.

## Interpretation and columns

The distance is offset times h, measured along the exact outward normal. Each quadrant of a parallel curve has a straight length 0.5−r, a quarter circle of radius r+offset×h and a second straight length 0.5−r. Tangents on both halves run toward the rear stagnation axis. The contour is sampled uniformly in its own arclength at the midpoints of n equal subintervals per quadrant. Zero-extended bilinear interpolation of the two Cartesian mean velocities precedes projection onto the unit tangent. We apply the same linear operation to the predicted and DNS mean fields.

- wall_cases.csv gives all 13,440 records covering the two quadrature sizes. trace_rms is the area-free RMS over 4n points of the signed tangential error in units of inflow speed. dns_rms is the corresponding reference norm. rel_pct is 100 times their ratio. The velocity fields are time means throughout. These data cannot give the time average of instantaneous speed error.
- The secondary reversal indicators use the two downstream quadrants. reverse and dns_reverse give the fractions of the sampled length having negative mean tangential velocity. reverse_error is the absolute difference of these fractions. sign_diff is the fraction with differing directional labels, strong_diff the disagreement rate among samples passing the DNS speed cutoff of 0.01 and strong_frac the retained fraction. single counts quadrants with exactly one transition from positive to negative, where zero is classified as nonnegative. paired_single requires this pattern on both reference and estimate. These diagnostics concern the offset curve. They cannot locate wall separation or determine wall shear.
- wall_summary.csv reports medians at 256 points per quadrant and sums of the three single-transition counts. wall_pairs.csv reports matched comparisons within site, group, quadrature size and offset. A win means the listed method has a smaller error than ref by more than 1e−10. Median_difference is computed after taking paired differences. wall_geometry.csv records total curve length, maximum dry weight and fraction of points whose stencils touch dry centers. wall_wet.csv compares the 1h endpoint with the same stencil after renormalizing the wet weights.
- The independent check reconstructs tangents from the exact outward normals, uses scipy.ndimage.map_coordinates on the Cartesian error components and compares every RMS score. It retains the same geometry samples and corrections. The maximum discrepancy was below 1.4e−16. Doubling the total number of samples from 1024 to 2048 changed the 2h scores by at most 1.14e−5. No SQ versus FQ or clip004 versus FQ win count changed at any offset. At 2h and 3h all stencil entries used are wet. At 1h the maximum dry weight with the main quadrature was 0.06061. Renormalizing wet weights retained every one of the two specified paired rankings at 1h.

## Diagnostic results

| Group and site | SQ below FQ at h, 2h, 3h | Clipped SQ below FQ at h, 2h, 3h | Median 2h SQ | Median 2h FQ | Median 2h clipped |
|---|---|---|---|---|---|
| Main front (105) | 105, 56, 35 | 105, 70, 69 | 0.02481 | 0.02681 | 0.02557 |
| Main rear (105) | 105, 64, 64 | 105, 70, 65 | 0.01403 | 0.01541 | 0.01429 |
| Additional front (35) | 0, 35, 35 | 0, 35, 35 | 0.01830 | 0.02046 | 0.01865 |
| Additional rear (35) | 3, 35, 34 | 3, 35, 34 | 0.01049 | 0.01141 | 0.01049 |

At the primary 2h location the median paired difference SQ minus FQ was −0.000143 at the front and −0.000398 at the rear of the main group. Clipping uses the same allowance 0.004 as the original comparison. It improved the score relative to FQ in a majority of main conditions at each site and offset. This did not extend to all shapes. At the front circle, all 35 conditions favored SQ over FQ at h and all 35 favored FQ over SQ at 2h and 3h. At 3h clipped SQ improved upon the uncorrected baseline in only 11 front and 31 rear cases out of 105. At 2h, directional disagreements after excluding weak reference velocities tied for SQ and FQ in 105 front and 96 rear cases. Only 127 of 210 downstream front-body quadrants and 124 of 210 rear-body quadrants displayed exactly one positive-to-negative change in the 2h DNS trace. A universal separation-angle comparison would discard many cases and has no physical justification in these data.
