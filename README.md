# Section totals and local mass balance

Replication files for *Testing Section Totals before Transferring Cell Velocities to a Locally Balanced Flow Model*.

The transfer problem starts from cell-centered velocity fields near two cylinders in tandem. The code tests which section totals can be recovered while balancing every cell and limiting changes in boundary and interior speeds. It also scores velocity and scalar transport after reconstruction.

**[Download S1.zip](https://github.com/NahcnoB/section-flux-transfer/releases/download/v1.0.0/S1.zip)** for the complete, offline replication package, including processed statistics and reference outputs. The repository tree contains the analysis source for inspection, the DNS solver and the prediction code. GitHub’s automatic source archives omit the processed data.

## Reproduce the analysis

Download S1.zip into the repository root. Use Python 3.10 in a fresh environment. The following commands verify the download, unpack it into a new working directory and check the supplied inputs.

    shasum -a 256 -c S1.zip.sha256
    python3 -m zipfile -e S1.zip reproduction
    cd reproduction/S1
    python3 -m pip install -r current/requirements.txt
    python3 -B run.py prepare

For the complete analysis run the following command from the same extracted S1 directory. Keep Python assertions enabled.

    python3 -B run.py

The full run compares 76 earlier tables and 15 additional tables. See [S1 instructions](S1/README.md) for the staged options. The derived table rows will be in replay/tables. The technical notes are in current/Technical_Notes.pdf inside S1.zip.

## Generate flow fields and evaluate predictors

- [DNS solver and driver](dns/README.md) include the original solver, a preview of the production command and a small offline test. A full simulation is computationally expensive.
- [Velocity prediction](prediction/README.md) includes the primary near-body inference routines and the separate mean predictor at radius ratio 3/16. To check the latter against the extracted inputs from the repository root, run the command below.

      python3 -B prediction/check_prediction.py --data reproduction/S1/current/data

Raw DNS time series, individual residual histories, training runs and fitted weights are excluded. The main replication starts from the stored statistics. The primary predictor needs fitted inputs to infer a new flow. The separate mean predictor can be checked directly from S1. The published source covers the patches analyzed here.

## Interpretation

The allowance 0.004 was an illustrative value in the earlier clipping sweep. The section tolerance 0.03 and the RMS error 0.003 refer to different tests. The cases come from a development archive. Counts describe this archive and do not establish accuracy in a new flow.
