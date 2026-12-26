# Velocity prediction on the native cylinder patches

This directory contains the prediction steps used to define the inputs to the section-total study. It covers the two 64 × 64 patches. The full-domain wake readout, downstream corrections, DNS records, fitted weights, source training snapshots and optimization pipelines are outside this directory. The primary model was fitted during earlier in-house development. The flux analysis reused stored predictions.

## Run the checks

From this directory, with Python 3.10, NumPy 2.1 and SciPy 1.15 or compatible versions, run

    python -B check_prediction.py
    python -B check_prediction.py --data ../S1/current/data

The first command exercises the prediction functions on synthetic inputs created in memory. The second also rebuilds the 35 separate-radius cases from the released source means. Both bodies and both velocity components are checked against the target mean minus the archived residual. The reference is used only for scoring. The scripts make no network requests.

## Mean predictor for radius ratio 3/16

For a fixed surface gap and Reynolds number, supply the two mean velocity fields at radius ratios 1/8 and 1/4. Each field has shape (2, 2, nwet) in body order front, rear and component order u, v. The last axis follows the wet centers in row-major order. The predictor fills dry centers with zero, averages on the Cartesian grid and retains the wet centers at 3/16.

    from predictor import mean_predictor
    mean = mean_predictor(lower, upper)

This comparison uses time means over stored frames 91–990. It has no training step. The optional wall transfer in S1 is a separate correction.

## Primary predictor

The 210-condition development grid was divided by excluding one radius at a time. The flux analysis uses the 105 conditions at radius ratios 1/4, 3/8 and 1/2. The two bodies give 210 sites. All inputs below are dimensionless. Time increments refer to saved samples. Fitted quantities must be supplied by the caller. The original fitted parameters are excluded from this code release. Consequently the original primary model cannot be retrained or evaluated from a new snapshot with these files alone. The study calculations in S1 start from processed fields and residual statistics.

For the patch calculation from an initialized state, use

    from predictor import predict
    mean = predict(radius, state, tags, model, rates, omega)
    samples = predict(radius, state, tags, model, rates, omega, leads=[0, 1, 900])

The default result averages the 900 future samples. Lead zero denotes the initial estimate at frame 90. Supplying leads adds a leading time axis. The remaining axes follow the mean predictor convention.

| Input | Definition |
|---|---|
| radius | Radius divided by body width |
| state | 200 independent real coordinates. Static indices 0–31. Real pair entries 32–103 and 176–187. Imaginary entries 104–175 and 188–199 |
| tags | 84 integers in 0–14 assigning pairs to angular rates |
| rates | 15 base angular rates in radians per stored sample |
| omega | Estimated fundamental rate in the same units |
| model | Mapping with normalization vectors mu and sd of length 201 and arrays A and W of shape (4032, 201, 4). The 201 columns include the affine coordinate. The four outputs are front u, front v, rear u and rear v |

The first three oscillations use quadratic interpolation among three of 13 phase shifts spaced by 0.5 radians at lead 900. The patch readout uses two polar grids with 192 angles and 21 radial positions. The weights are 1 − 4r² for the fixed radial coordinate and 4r² for the wall-fitted coordinate. The 72 dependent coordinates of the full-domain implementation do not enter the patch output.

### Initial observation and rate

- **complete** takes the two observed velocity components in the common mask of shape (64, 256). Use observed_indices to obtain the observed, missing and regression feature indices in flattened (component, row, column) order. Pass the observed vector of length 21152. The source arrays have 1408 and 11136 columns, respectively, with one row per source snapshot. The original source snapshots were frames 0, 30, 60 and 90 at each of the other 175 conditions. Reflection and the ridge solve are performed by the function. Only frame 90 is used for the target.
- **clock_features** uses the first 88 observed columns. **estimate_rate** combines the resulting 352 features with 23 nonconstant terms in the gap, squared radius and Reynolds number. Its fit mapping contains g and m (centers of length 23 and 352), scale and s (positive scalar scales), mean (log-rate intercept) and coef (375 selected ridge coefficients).
- **encode** applies the area-weighted inverse to a completed registered field of shape (2, 64, 256). Supply the conditional basis (272, 32768), center (32768 entries), mixing matrix (200, 72), prior mean (200), prior covariance (200, 200) and positive regularization parameter eta. The returned independent state enters predict. Estimating these priors and the polar readout weights requires additional source information.

## Provenance and checks

The code adapts the in-house implementation. The grid routine in patch_grid.py is unchanged from the archived mesh routine. The observation completion and inverse follow the cross-readout implementation. The rate fit evaluation follows the radius-area polynomial model. The temporal coefficients and patch readout follow the frozen rotations, operators and spatial routines. The separate mean predictor follows the Cartesian mean construction in the initial flux input assembly.

During packaging, the primary inference path from archived initial states and rate features was compared with the stored development outputs at all 105 primary conditions. Maximum absolute differences were below 6 × 10⁻¹⁷ for the fundamental rate and 2.5 × 10⁻¹⁵ for the predicted patch means. The separate mean comparison gave a maximum difference of 2.8 × 10⁻¹⁷ over 35 conditions. These are implementation checks on existing records. The primary comparison requires the original fitted arrays. The optional S1 check above is independently runnable for the separate predictor. The completion and inverse routines were exercised on synthetic inputs during packaging.
