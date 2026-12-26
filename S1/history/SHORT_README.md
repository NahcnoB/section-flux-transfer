# Local reference sensitivity on a shorter domain

Only one matched parameter combination has this comparison. Both circles have radius 0.5, gap 5, Re = 150 and two components. At each body, keep the square patch of side 2 centered on the body. The original velocity was stored at cell centers. Check the solver coordinates, the spacings and the wet mask separately in each file. All runs used height 20, a discard of 600 and a snapshot interval of 0.1. The short domain places the outlet at x = 32.5. The main study uses x = 42.5 and discard 1800.

| Run | Near-body h | Time step | First selected time | Last selected time |
|---|---:|---:|---:|---:|
| Short reference | 1/32 | 0.00625 | 609.106250 | 699.006250 |
| Half step | 1/32 | 0.003125 | 609.103125 | 699.003125 |
| Refined grid and step | 1/40 | 0.005 | 609.105000 | 699.005000 |

## Portable comparison

Run `python -B short_grid.py` from S1 with `data/short_means.npz`. Run `python -B short_check.py` for a separate SciPy interpolation check. No connection to a remote system is needed. The NPZ contains time means over wet cells and metadata only. The first two axes are site (front, rear) and component (u, v). The last axis follows wet centers in row-major order on the native grid with x varying fastest.

Each run contributes two estimates of mean velocity. For the original record, take its consecutive indices 91 to 990 inclusive. For the second, linearly interpolate to 900 evenly spaced times across the shared interval [609.10625, 699.003125] and average. All interpolation inputs use the same 900 native frames. Array keys with `_aligned` refer to the second estimate.

For the refined near-body grid, interpolate both components to the wet centers of the original grid. Use ordinary bilinear interpolation for fully wet stencils. At mixed stencils, compare two wall treatments. For `zero`, set each dry value to zero. For `wall`, average the ratio of each wet velocity to its positive wall distance with the bilinear weights normalized over the wet centers. Multiply the result by the target wall distance. The second rule reproduces a velocity proportional to distance on mixed stencils. It assumes near-wall linear behavior. Of 212 wet corner cells per site, 44 have mixed stencils. The sum of wet weights is at least 0.625.

The routine `short_shifts()` returns `base`, `half`, `zero` and `wall` and the corresponding common-time keys. The first contains the short reference itself. The others are velocity changes from the short reference, in the same wet ordering. Any use of these changes as fixed offsets of the main reference is a diagnostic assumption.

The table reports the Euclidean norm of the shift of the mean over both velocity components on 212 corner cells, as a percentage of the corresponding short-reference mean norm. It uses the original sample indices. A second table in `result/short_sensitivity.csv` includes the common-time calculation. The largest norm of the difference between the two estimates of any shift is below 0.000674% of the original short mean norm.

| Change | Front (%) | Rear (%) |
|---|---:|---:|
| Half step | 0.0000761 | 0.001109 |
| Refined grid and step, zero extension | 2.02161 | 1.40809 |
| Refined grid and step, wall distances | 2.46996 | 1.77171 |

These shifts combine discretization, finite-window variability and spatial transfer effects. They do not give a continuum error bound, a convergence order or an uncertainty interval for the main archive.


The short reference does not record its inlet distance as an HDF5 attribute. Both alternative runs record 10.
