"""Replay the processed sensitivity comparisons and rebuild the local masks."""
from pathlib import Path
import csv
from math import isclose
import numpy as np

HERE = Path(__file__).resolve().parent


def read(name):
    with (HERE / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def relative(a, b):
    """Percent difference, relative to b."""
    return 100 * (float(a) / float(b) - 1)


def isolated():
    records = {int(row["line"]): row for row in read("isolated.csv")}
    assert len(records) == 15
    fields = ("St", "CD_mean", "CL_rms")
    print("Isolated bodies, 100 (a/b - 1) in percent")
    print("rows a,b    St       mean CD    rms CL")
    for name, pairs in [
        ("h = 1/32 vs 1/48", [(4, 3), (10, 9), (15, 14)]),
        ("h = 1/32 vs 1/64", [(10, 8)]),
        ("inlet,height = (10,20) vs (30,60)", [(1, 2), (4, 7), (10, 13)])
    ]:
        changes = []
        print(name)
        for i, j in pairs:
            a, b = records[i], records[j]
            assert (a["Re"], a["rho"]) == (b["Re"], b["rho"])
            if name.startswith("h"):
                assert (a["inlet_D"], a["height_D"]) == (b["inlet_D"], b["height_D"])
            else:
                assert a["h_inverse"] == b["h_inverse"]
            z = [relative(a[k], b[k]) for k in fields]
            changes.append(z)
            print(f"{i:2d},{j:2d}  ", *(f"{value:10.6f}" for value in z))
        print("peak abs", *(f"{value:10.6f}" for value in np.max(np.abs(changes), axis=0)))


def tandem():
    records = read("tandem.csv")
    assert len(records) == 8
    print("Tandem, St of a and b, then 100 (b/a - 1) in percent")
    for a, b in zip(records[::2], records[1::2]):
        assert a["comparison"] == b["comparison"]
        assert (a["member"], b["member"]) == ("a", "b")
        assert all(a[k] == b[k] for k in ["rho", "gap", "Re", "discard"])
        x, y = float(a["St"]), float(b["St"])
        print(f"{a['comparison']:16s} {x:.9f} {y:.9f} {relative(y,x):+.6f}")


def geometry(r):
    """Local coordinates in cell widths. Vertical faces are indexed by [y,x]."""
    def signed(x, y):
        qx = np.abs(x) - 16 + 32*r
        qy = np.abs(y) - 16 + 32*r
        return (np.hypot(qx.clip(min=0), qy.clip(min=0))
                + np.minimum(0, np.maximum(qx, qy)) - 32*r)

    faces = np.arange(-32, 33, dtype=float)
    centers = faces[:-1] + 0.5
    # Samples include both endpoints. Integrate the part with positive
    # linearly interpolated signed distance on each of the 32 subsegments.
    ordinate = faces[:-1, None, None] + np.arange(33)/32
    p = signed(faces[:, None], ordinate)
    first, last = p[:, :, :-1], p[:, :, 1:]
    both = (first > 0) & (last > 0)
    split = (first > 0) ^ (last > 0)
    length = both.astype(float)
    length[split] = np.maximum(first[split], last[split]) / np.abs(first[split]-last[split])
    u = length.mean(axis=2)
    u[(p[:, :, 16] <= 32.e-12) | (u < .02)] = 0.
    v = u.T
    active = (u[:, :-1] + u[:, 1:] + v[:-1] + v[1:]) > 0
    x, y = np.meshgrid(centers, centers)
    wet = signed(x, y) > 0
    corner = wet & (np.maximum(abs(x), abs(y)) < 16)
    support = np.zeros_like(wet)
    for j, i in zip(*np.nonzero(corner)):
        support |= (x-centers[i])**2 + (y-centers[j])**2 < 64
    support &= wet
    eligible = ~wet | support
    inside = u[:, 1:-1]
    chosen = inside[eligible[:, :-1] & eligible[:, 1:]]
    assert not np.any(wet & ~active)
    return dict(wet=wet.sum(), active=active.sum(), active_dry=(active & ~wet).sum(),
                support=support.sum(), open=(u>0).sum(), internal=(inside>0).sum(),
                dof=(chosen>0).sum(), aperture_sum=u.sum(), internal_sum=inside.sum(),
                dof_sum=chosen.sum())


def checks():
    rows = read("native_counts.csv")
    assert len(rows) == 7
    for row in rows:
        for key, value in geometry(float(row["rho"])).items():
            assert isclose(float(row[key]), value, rel_tol=0, abs_tol=5.e-10), (row, key, value)
    print("Seven local mask and aperture checks passed.")
    # This audits the reported counts only. The original coordinate arrays
    # and their full-grid generator are outside the distributed supplement.
    table = read("grid_matches.csv")
    pairs = {(float(z["r"]), float(z["g"])) for z in table}
    assert len(table) == len(pairs) == 42
    assert pairs == {(r, 4+k/4) for r in (0, .0625, .125, .25, .375, .5) for k in range(7)}
    assert all(int(z[key]) == 5 for z in table for key in ("n", "x", "y", "dx", "dy", "solid"))
    print("The archived match counts sum to 210 cases for each of five geometry arrays.")


if __name__ == "__main__":
    isolated()
    tandem()
    checks()
