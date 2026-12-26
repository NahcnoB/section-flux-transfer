# Section tests and supporting analyses

## Reproduction

Run python3 -B run.py from the extracted S1 directory for the complete
calculation, including checks against the older correction experiments.
For only the section experiments, run python3 -B rebuild6.py. This shorter
route computes the v6_ tables in result/ without reading the reference
tables. The final cross-check audit6.py also needs the earlier flux.csv and
report_edge.csv, generated in the full run. Keep assertions enabled.

Input and output velocities are in units of inflow speed and volume flows
per span are in units of inflow speed times body width. The subscript 6
separates these scripts from the earlier analyses. Use i and site as the
joint key. The grid is identical at the two sites for a given radius. Sites
in one flow are paired. Rows with r=0.1875 have a different prediction rule
and should be kept separate. The three other radii give 210 site records.
The earlier archive entries on the original condition grid serve as
provenance. Use PLAN6.md for timing and study design.

## Exact and relaxed recovery

sections6.py constructs C, H, G and the aperture discrepancy on the open
faces. It checks the connected cell graph, removes faces fixed to zero by
single-face balances from the discrepancy and tests that elementary four-cell
circulations span the remaining discrepancy image. The retained orthonormal
basis is B in the Python class Model. It is separate from the proposal B
stored as d{i}. The positive singular values and rank check are reported in
v6_geometry.csv. A directed edge speed changes a station total by its
aperture times the speed, in grid-spacing units. The left and right sums
and the bottom-minus-top differences bound the outer peak. The dual
coordinates in peak() verify the primal solution, including both side sums.
The full and reduced programs assume no momentum equation or interior
amplitude bound. A positive peak remains necessary if further restrictions
are imposed. A zero peak requires a separate check of such restrictions.

* v6_cases.csv contains the exact-report exterior minimum t, minimum uniform
  report tolerance fixed_delta at fixed edges, RMS section error Qerror
  relative to the target condition's DNS mean, and a numerical residual.
  base is the unmodified prediction. dns is the matching simulation mean.
  plus_B adds both components of the tapered proposal before initialization.
  strip replaces both components on the union of interior wet steps only.
  corner replaces all wet centers inside the circumscribed square. wall
  replaces all wet centers within one spacing of the exact wall. non_strip
  and other replace the complements of strip and wall. adjacent averages
  the two neighboring DNS means in Reynolds number at an interior setting,
  with gap, position and radius fixed. The original reports and balanced
  start are recomputed each time. short_base, short_half, short_zero and
  short_wall use the short-domain means directly (see SHORT_README.md).
  These inputs differ from the reference-shift experiment in report_tie.csv.
* v6_path.csv evaluates t at 30 tolerances, including zero. A tolerance above
  the independently computed zero-edge threshold gives zero directly.
  v6_scale.csv uses the maximum fixed_delta across primary DNS means. The
  held_ columns omit the current primary radius in the maximum. The 3/16
  comparison uses all primary DNS controls. These are data-based scales.
* v6_sets.csv includes middle 32 columns, outer 32, column 32 only (zero
  based), and alt with the interpolated outer normals adjusted by a common
  outward offset to balance the patch. alt uses all columns. Relative
  tolerances were examined afterwards in limits6.py and v6_limits.csv.
  The relative field is the least common fraction of each absolute original
  report at fixed edges. The unchanged fields give the mismatch with no
  interior action. locked uses rows of the discrepancy with no internal
  freedom. The taper replaces with DNS up to distance h and multiplies
  the replacement by a half cosine falling to zero at 3h. neighbor reuses
  one neighboring DNS mean at Re+12.5 or at Re-12.5 for the last level.
  A neighbor used as both input and target simply repeats a DNS control.
* v6_columns.csv records q in speed units, one maximizing report weight,
  and the contributions by output column and input column. The input
  contribution applies the transposed linear map to this weight and
  multiplies componentwise by prediction minus DNS mean. The input
  contributions plus the signed DNS term equal t. v6_attribution.csv
  gives the sum on each set and the location of the largest absolute
  signed cell contribution. Different maximizing weights can give
  different partitions. Replacing a cell set and optimizing afresh is
  a separate test. Coefficients and their attributions can change under
  degenerate LP pivots on other solver versions.
* controls6.py applies streamwise perturbations of both signs on each DNS
  input at a strip center of minimum wall distance (row-major tie break),
  row 5 in the same column, and row 5 column 5. cycle denotes the mean
  of balanced face increments on the four shared faces of rows and columns
  5 and 6. Its largest center component equals the single-cell amplitude.
  v6_unit.csv reports isolated unit perturbations. v6_perturb.csv reports
  the superpositions. A cycle has zero face imbalance before averaging.
  Mapping the resulting centers to provisional faces can change its balance.
* repair6.py constructs an explicit fixed-edge solution using only elementary
  cycles with nonzero report effects. v6_repairs.csv gives the peak speed
  change within this smaller space at the two example tolerances and at
  the site's own minimum. In internal6.py all interior faces may change.
  Endpoints of closed and external faces are identified. Parallel graph
  edges use the minimum aperture as length. The remaining potential
  differences divided by aperture give the speeds. The code checks the
  space dimension, extends the optimized values to every vertex and
  verifies the full equations. v6_internal.csv includes feasible predictions
  at 0.005 and all DNS controls at the primary DNS maximum. Costs are
  relative to the same balanced start. These are additional diagnostics.
* check_full6.py solves the unrestricted sparse face problems independently
  on four inputs per mask at g=4 and Re=100 in front. v6_full.csv and
  v6_reduced.csv give four boundary minima and one fixed-edge tolerance
  per input. check_inside6.py independently checks the six nonzero internal
  cases at the same gap and Reynolds number by scaling all internal speeds
  by the unknown peak and maximizing its reciprocal. The full-face result
  is in v6_full_inside.csv. Numerical pass thresholds are 1e-8 in the
  stated units. Computed exact zeros can differ by roundoff.

## Earlier experiments retained for context

The remaining files reproduce the initial velocity and transport comparisons
on the same archive. Their test order, method names and earlier figure labels
are historical. They do not define the current section tolerance. In particular
epsilon in CV_PLAN.md constrains an arithmetic face sum before a separate
balance projection. Delta in the section calculation constrains a stored
wet-center sum after enforcing local balance.

For nested wet masks the common cell-pair flux is h/2 times the sum of
the two adjacent streamwise velocities over shared wet rows. Subtracting
twice this flux from the sum of the two center sections leaves h times
the streamwise sum on the exposed strip. Holding all three totals fixes
this strip sum. For a framewise target, the least squared strip error
contributed by a residual sum s over m cells is s squared divided by m.
Equal residuals attain it when there is free space to compensate in the
other wet cells. Requiring only the time mean uses the squared mean sum,
and a static correction also retains temporal variance. These constructions
can require the unknown residual and arbitrarily large changes elsewhere.
The row-space tests, manufactured ellipse fields and separate cell-based
closures in the historical analyses assess this specific restriction.

In the actual staggered comparison the chosen compact faces are the
open internal faces whose adjacent centers are dry or on the support of B.
A thin singular-value decomposition restricts each least-squares fit to
the admissible velocity range. Start is the center field after initial
balancing. The free and fixed rows of report_velocity.csv compare the
same proposal with and without retaining the section sums of Start.
The external speeds do not change. The later scalar solver rebuilds
its own face flows on the wet mask. For imbalances Jq+b it subtracts
J-transpose times lambda where J J-transpose lambda = Jq+b with one
gauge fixed. Incoming concentration is zero, the wall concentration is
one and the wall releases 2 kappa (1-c) through the half-cell distance.
Internal flux from i to j is kappa times [B(-f/kappa)c_i -
B(f/kappa)c_j], with B(z)=z/(exp(z)-1) and B(0)=1. The outer flows
are balanced by subtracting their mean outward flow. Each body has its
own open patch. A change in total release need not have the same sign
as a change in profile error. See report_scalar.csv and the earlier
protocols for the upwind and subdivision checks.

The omitted-radius arithmetic-face tolerance comparison passed the
velocity and both transport criteria in four of six groups. The front
quarter-radius and rear circular groups failed. This comparison uses a
different rule from the four noncircular groups that passed the
staggered sensitivity test. It cannot supply a user tolerance on the
stored section reports. The supplementary tests use processed statistics
and code. They do not reproduce the upstream predictor training or the
underlying direct numerical simulations.

## Additional closed form and a worked example

After examining the initial results we derived a shortcut for selecting
sections. Each nonzero column of R after removal of forced zeros acts on
one report or on two neighbors. A single report fixes its left-null
weight to zero. A pair gives a ratio. Propagate the ratios along a connected
chain. If a zero is forced anywhere, or if two ratios conflict, omit that
whole chain. Otherwise the chain supplies one weight vector, normalized by
its 1-norm. chains6.py implements this recursion and checks the resulting
basis. It checks v6_cases.csv, nonuniform bounds relative to the original
reports, and 160 additional synthetic section selections and positive
tolerance profiles (seed 551021). The latter compare with reduced LPs.
The four example solves in pair6.py instead use all open faces and a
separate streamfunction projection of the initial field.

Use v6_chain_weights.csv for the four masks in this work. Within each
radius, group rows by mode. A mode is relevant only if its entire set of
indices j is requested. For the dimensional discrepancy Q(z)-Q(H f0)
expressed in the paper's units, sum the products of the signed weights
and discrepancies in that mode. The largest absolute sum over relevant
modes is the minimum uniform tolerance. If none is relevant it is zero.
For individual allowances, compare the absolute sum for each mode with
the sum of the absolute weights times the allowances in that mode. This
uses no reference flow. Do not reuse the weights on a changed grid.
v6_chains.csv also shows the threshold locked using only singleton modes,
and the endpoints of one maximizing mode. v6_chain_tests.csv and
v6_pair.csv give the selected-section checks.

For example, from S1 run python3 -B sections6.py, then python3 -B limits6.py,
python3 -B chains6.py and python3 -B pair6.py. For the rear circle at
g=4.25, Re=100 the isolated reports 24 and 25 each require zero tolerance.
Together they require 0.03305847 in units of U_inf D. At 0.03 the least
boundary change is 0.00086021 in units of U_inf. All indices start at zero.
