"""Check the frozen source, saved region geometry and a tiny end-to-end run."""
from pathlib import Path
import csv
import hashlib
import subprocess
import sys
import tempfile

import h5py
import numpy as np

from case import DRIVER, DT, GAPS, RADII, ROI, STEP
import dns2d
import dns2d_ib

ROOT = Path(__file__).resolve().parent
SOURCE = {
    "dns2d.py": "bd663ce65b449b4caa034c0ae42acec813e0b4d6173924b992a612db733cb15e",
    "dns2d_ib.py": "af62a655fefde6fbd238d4bf90b7f4d46e416f7bd2c5c5b4e2c752cee5759341",
    "run_case_ib.py": "aa10b631bc29348825af137a563c26a5248c258920ad5cab9ea61bf82d54ad06",
}


class Geometry(dns2d_ib.SolverIB):
    """Only the grid and masking paths are needed for the saved array test."""
    def _build_poisson(self):
        pass

    def _build_poisson_ib(self):
        pass

    def _wall_coefficients(self, *args):
        pass


def check_mesh():
    with (ROOT / "geometry.csv").open(newline="") as src:
        rows = list(csv.DictReader(src))
    expected = {(r, g) for r in RADII for g in GAPS}
    for row in rows:
        r, g = float(row["radius"]), float(row["gap"])
        expected.remove((r, g))
        wake = ROI[1] + 1 - (2 + g)
        xf, yf, bodies, gap = dns2d.make_grid(
            S=g, h=STEP, Lwake=wake, Ld=wake + 10, H=20, Lu=10)
        centers = [((x0 + x1) / 2, 0) for x0, x1, *_ in bodies]
        s = Geometry(xf, yf, centers, r, 100, DT)
        assert s.step_count == 0 and g == gap
        i = np.flatnonzero((s.xc >= ROI[0]) & (s.xc <= ROI[1]))
        j = np.flatnonzero((s.yc >= ROI[2]) & (s.yc <= ROI[3]))
        assert (len(i), len(j)) == (int(row["nx_roi"]), int(row["ny_roi"]))
        arrays = dict(x=s.xc[i], y=s.yc[j], dx=s.dx[i], dy=s.dy[j], solid=s.solid[np.ix_(i, j)])
        for key, arr in arrays.items():
            digest = hashlib.sha256(np.ascontiguousarray(arr).view(np.uint8)).hexdigest()
            assert digest == row[key], (r, g, key)
    assert not expected
    print(f"Verified five geometry arrays at each of {len(rows)} radius-gap pairs.")


def smoke_test():
    # These parameters deliberately fall outside the study. No production DNS.
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "smoke.h5"
        args = [
            sys.executable, "-B", str(DRIVER),
            "--Re", "83", "--S", "3", "--r", "0.25", "--H", "8",
            "--Lu", "3", "--h", "0.125", "--dt", str(DT),
            "--snap", "0.0125", "--Ttrans", "0", "--nframes", "5",
            "--roi", "-1.5", "10", "-2", "2", "--out", str(target),
        ]
        subprocess.run(args, check=True, capture_output=True, text=True)
        with h5py.File(target, "r") as f:
            assert f.attrs["solver"] == "dns2d_ib" and f.attrs["S"] == 3
            assert f["hist"].shape == (9, 5) and np.isfinite(f["hist"][:]).all()
            np.testing.assert_allclose(f["t"][:], DT * np.arange(1, 10, 2), rtol=0, atol=1e-12)
            assert 0 < f["solid"][:].sum() < f["solid"].size
            for key in ("u", "v"):
                assert f[key].shape == (5, len(f["x"]), len(f["y"]))
                assert f[key].dtype == np.dtype("float32") and np.isfinite(f[key][:]).all()
    print("Verified nine steps, five HDF5 snapshots and the force history on a coarse mesh.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O. Checks use assertions.")
    for name, expected in SOURCE.items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected, name
    print("Verified all three original source files.")
    check_mesh()
    smoke_test()
