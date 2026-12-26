# Internal follow-up plan for section tolerances and input attribution

This plan precedes the new intervention and tolerance runs. It follows the
earlier exact-report analysis and its review, including an exploratory
reduction on three masks, two algebraic counterexamples and a re-tabulation
of the Start comparisons. The data have been used repeatedly. There is no
independent holdout or external registration.

* All 35 gap/Re combinations and the two sites at each of the three original
  radii. Keep the 35 conditions at 3/16 separate, using the archived alternative
  prediction (interpolation of two means). Compare group medians and paired
  counts. At every change of input recompute both the balanced start and
  the original reports unless specifically testing a fixed boundary.
* Compare base, base plus the full tapered proposal B, replacing only the
  wet corner strip cells from the common-face identity (both components)
  by the DNS means, all wet corner cells, and centers within one grid
  spacing of the wall. Replace the complementary set as a reverse control.
  Use the DNS means themselves as a reconstruction control. A nearest
  condition DNS mean used as the entire input repeats a DNS control,
  so also compare the average of the two adjacent Reynolds-number DNS
  means at interior Reynolds numbers. Compare the available short-domain
  means and both interpolants to h=1/32 at the one circular condition.
* Solve the minimax problem for all 64 reports at uniform absolute
  tolerance delta in units U_inf D. Include exact recovery, 0.0001,
  0.001 and 0.005 and a grid to 0.08. Solve separately for the least
  tolerance at zero edge change. Test separation of the maximum DNS and
  minimum predicted threshold on the three primary masks and check the
  same comparison at 3/16. Also apply the maximum primary DNS tolerance
  to the other inputs. This is an internal scale, not an acceptance limit.
  Check reuse across radii by calibrating on the other two DNS masks.
* Resolve the zero-tolerance defect by linear input component and
  column using a maximizing dual weight; compare its signed contributions
  with the nonlinear changes after replacement. Consider different optimal
  weights possible. Evaluate localized streamwise perturbations of equal
  amplitude (0.01, 0.1, 0.5 U_inf and their negatives) on DNS means at
  a strip and at a fully open cell, including a same-column control.
  Contrast a balanced 2 by 2 circulation on fully open interior faces.
  Separate the effect of averaging back to centers from exact face balance.
* Control for the report set (body columns, exterior columns and an
  individual mid-patch section) and the chosen edge condition. Report
  both the reduction in t and what remains. Do not infer that curvature
  alone causes the incompatibility. A tie or negative result narrows the
  claim. A method comparison against the balanced start is required.
* Verify the reduction against the original exact-report programs, full
  sparse LPs on each radius at g=4, Re=100 in front, counterexamples and
  primal/dual checks. Retain discrepancies and resolution limits.
