# Generating the reference velocity fields

This directory contains the in-house two-dimensional incompressible flow solver used for the tandem-cylinder archive. It can generate the cell-centered velocity snapshots used upstream of the transfer study. To reproduce the paper’s tables directly, start from the processed inputs in [S1](../S1/README.md). Neither pathway requires a connection to a computing cluster.

## Quick check

From this directory, use a Python 3.10 environment. The package versions in [requirements.txt](requirements.txt) are the versions used for the local checks. Keep Python assertions enabled.

    python3 -m pip install -r requirements.txt
    python3 -B check.py
    python3 -B case.py --radius 0.5 --gap 4.25 --re 100 --out case.h5

The last command prints the exact invocation without starting the production calculation. For one full simulation, choose a fresh output path outside the repository and add the explicit run flag.

    python3 -B case.py --radius 0.5 --gap 4.25 --re 100 --out ../../case.h5 --run

A full case takes 326,385 time steps, including the initial transient. The two velocity arrays alone occupy about 2.1 GB per case before compression. The wrapper refuses to overwrite an existing output. The original driver opens its output in write mode and can overwrite files if invoked directly.

## Geometry and sampling

Both bodies have unit width, unit inflow speed and centers at (0.5, 0) and (1.5 + g, 0). The gap g is the clear distance between the bodies. The radius is the normalized corner radius of a rounded square.

| Parameter | Settings in the wrapper |
|---|---|
| Radius | 0, 0.0625, 0.125, 0.25, 0.375, 0.5 on the original grid |
| Additional radius | 0.1875 for the separate comparison |
| Gap | 4 through 5.5 in steps of 0.25 |
| Reynolds number | 100 through 150 in steps of 12.5 |
| Domain | [−10, 42.5] × [−10, 10] |
| Saved region | [−1.5, 31.5] × [−3, 3] |
| Near-body spacing | 1/32 |
| Time step and output interval | 0.00625 and 0.1 |
| Initial transient and frame count | 1800 time units and 2400 snapshots |

The original six radii, seven gaps and five Reynolds numbers give 210 conditions. The primary comparison uses the three largest radii, with two body sites per condition. The additional radius uses the same sampling settings in the wrapper. Its 35 conditions are outside the 210-condition geometry manifest. The driver defaults alone do not specify the study domain or time step. The wrapper sets the required options and runs one case at a time.

## Output

The HDF5 datasets u and v have axes (frame, x, y) and use single precision. Each value is the arithmetic mean of the adjacent staggered face speeds for that component. A closed face contributes zero. Datasets x, y, dx and dy store center coordinates and cell widths. The Boolean solid mask identifies centers inside the body. The active pressure-cell mask can differ near the wall. Full staggered face fields are not saved.

The driver advances one step before recording frame zero after the nominal transient. Read the stored time vector t for the exact sample instants. The study uses zero-based index 90 for the observation and indices 91 through 990 for the 900-frame scoring interval. The hist dataset stores time and the front and rear drag and lift coefficients at every step, in that order. The driver’s short force summary is separate from the frequency diagnostics in [the archive notes](../S1/current/archive/README.md).

## Provenance and verification

The three original files are unchanged. Their SHA-256 values match [the source record](../S1/current/archive/source_sha256.txt).

- [dns2d.py](dns2d.py) provides the grid, staggered finite-volume operators, Runge–Kutta steps and pressure projection.
- [dns2d_ib.py](dns2d_ib.py) adds the signed-distance geometry, partial face openings, near-wall distances and force evaluation.
- [run_case_ib.py](run_case_ib.py) initializes the flow, applies the perturbation and writes snapshots and force histories.

[case.py](case.py) and [check.py](check.py) were added for the public release. NumPy, SciPy and h5py are installed separately. [geometry.csv](geometry.csv) contains grid sizes and array digests from the original development manifest identified as input_contract.json in the source record. Each of the five Reynolds numbers at a given radius and gap had the same five geometry digests. The file therefore stores one row per distinct geometry.

The local check verified the three source files and reproduced the exact coordinate, width and solid-mask digests for all 42 original radius-gap pairs. That check skips pressure factorization and time stepping. A separate test exercises the original driver on an off-grid coarse case with Reynolds number 83, gap 3 and spacing 1/8. It verifies nine steps, five temporary snapshots and a finite force history. This interval is too short for a shedding-frequency estimate. These tests do not establish grid convergence, validate force accuracy or reproduce complete production trajectories. Regenerating a trajectory can yield small numerical differences between systems. Raw production fields and previously trained model weights are absent from this directory.
