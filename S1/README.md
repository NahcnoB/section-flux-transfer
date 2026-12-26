# Supplementary file S1

## Start here

1. Open current/Technical_Notes.pdf for the mesh, predictor, input tests, failed and successful repairs, sensitivity of the reference, checks of the reductions and sequence of analyses. Current results are in current/results8 and current/reference. All counts refer to sites in a structured archive.
2. To reproduce, extract the complete S1 folder to a writable location, enter S1 and use a Python 3.10 environment. Install the packages once. Calculations then run offline. Keep assertions enabled. From this directory run

       python3 -m pip install -r current/requirements.txt
       python3 -B run.py

3. Inspect replay/tables and replay/result. The last line should start with PASS. The launcher checks the supplied files, assembles a local replay directory and runs both stages. It never retrieves data. Use a fresh extraction to repeat under different versions. Do not run the nested launcher directly.

The optional arguments to run.py are prepare (verify inputs and create replay only), base (recreate and compare the 76 earlier tables), new (recreate and compare 15 additional tables and print the current article tables) and compare (compare the additional tables already in replay/result). Stage new can use the supplied earlier results alone. In a full run it uses recomputed earlier results. The checks compare shape, columns, categorical values and numeric values with absolute and relative tolerances of 1e-8, including matching missing entries. Some routines use four workers. A run can take tens of minutes. To rebuild the technical notes separately, copy current/notes into a writable folder, enter it and run sh compile_notes.sh with TeX installed.

## Two short examples

After prepare, run the following from replay.

    python3 -B screen7.py .5 data/example7.csv
    python3 -B example8.py

The first uses the archived weights on the circular mask. Columns are zero-based. Give one row per requested section with its index j, target, total of the balanced start, and absolute allowance in units of inflow speed times width. It returns the minimum tolerance and the conflicts with a fixed exterior and unrestricted interior changes. The second example constructs an 80 by 80 grid, uses radius 0.30, rotation 21 degrees and offset (0.031, -0.049), and computes its weights afresh. It checks connectivity and range, constructs a discrepancy, and compares the certificate and boundary cost to full face programs. The limiting chain covers columns 27 and 28. Its threshold is 0.0244705 and exact recovery requires a boundary change of 0.135121. If range fails, check feasibility with the full equations.

## Where the numbers come from

The current directory contains working inputs, shared modules and plans used by this article. History preserves older analyses and supporting dependencies because the original integrated replay reads them. References to earlier article numbering, plans and wording in history, PROTOCOL.md or files named PLAN6 or PLAN7 are historical. The present guide and the technical notes determine the article mapping. The nested INPUT_SHA256.txt checks the earlier inputs after assembly. The outer SHA256.txt covers the distribution except itself.

* Table 1 and Figures 1, 2 and 5 define the setting. See pair6, v6_pair and v6_columns for the two adjacent sections. Figures 3, 4, 6 and 7 use report_runs, v6_cases, v6_limits, v6_path, v6_chains and v7_receiver. The input attribution plot is now in the technical notes.
* Table 2 comes from v8_tolerance. See v8_rank and v8_confirm for conditioning and comparison with the DNS reference. Table 3 combines v7_caps and v8_dnsfiles. Table 4 uses v7_receiver. Tables 5 and 6 use v8_recovery. See CONTROLS8.md for the matched starts, targets, reference changes, v8_ties and v8_tienorm. In the rounded comparison the actual netCDF round trip concerns predicted totals. DNS codes are tested algebraically using the same intervals.
* Figure 8 uses v8_break. Estart and Eclean are percent errors. Benefit equals Estart squared minus Eclean squared. Slope multiplies the squared RMS error in the 64 original totals. Critical is zero if there is no initial benefit. Check compares a direct sign calculation at 0.001 with the expectation. The rank column gives the number of independent sign variables. See v8_modes for the contribution of each cosine mode, v8_verify for direct solves and v8_supply for unrestricted exact transfers. The scalar records in v8_scalar use eight patterns per row. The first and last halves each contain two directions and their negatives. They are sensitivity samples.
* Table 7 uses v8_policy. All, blocks and sparse require 64 totals, 16 four-section means and 16 selected totals respectively. For the two-stage test retain all if used is true and otherwise take the blocks row. When both fail the recorded errors equal Start. Ratio is the minimum common multiple of the two numerical speed limits. Check v8_policy_check for independent full-face programs. A pass has no implication for accuracy. The neighboring totals need additional simulations. Grouping requires the receiver to allow a different request.
* In replay/tables the six TeX row files give Tables 2 through 7. Additional outputs include noise_summary.csv, budget_summary.csv and two-stage decisions in policy126.csv and policy70.csv. The latter refers to the 42 interior cases drawn from the separate set of 70. Keys are simulation i and site. The r column is the normalized radius, g the clear gap and Re the Reynolds number. Velocities are scaled by inflow speed. Scalar error columns ending in p and t denote release profile and total release. Suffix 0 denotes Start. Compare errors within site before taking medians.
* For other masks see GEO_README.md, v7_geo_masks, v7_geo_negative and v7_geo_spacing. The 352 masks include 90 at the original cutoff and 262 additional ones. For the study sequence read CONTROLS_PLAN8.md, NOISE_PLAN.md and POLICY8.md alongside the earlier plans. The budget sweep, modal explanation, split by body and norm comparison are follow-up diagnostics.

This archive supplies processed statistics, code and documentation. It does not contain instantaneous flow fields, model weights or training runs. Reproduction starts at the processed statistics. Files with numeric suffixes identify the analysis in which the code originated. They do not indicate that the current figures or tables have the same numbers.
