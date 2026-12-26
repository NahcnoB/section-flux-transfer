"""Print or run one tandem case. The frozen solver and driver are unchanged."""
import argparse
from pathlib import Path
import shlex
import subprocess
import sys

RADII = (0.0, 0.0625, 0.125, 0.25, 0.375, 0.5)
EXTRA_RADIUS = 0.1875
GAPS = tuple(4.0 + i / 4 for i in range(7))
REYNOLDS = tuple(100.0 + 12.5 * i for i in range(5))
DRIVER = Path(__file__).resolve().with_name("run_case_ib.py")
DT = 0.00625
STEP = 1 / 32
ROI = (-1.5, 31.5, -3.0, 3.0)


def command(radius, gap, reynolds, output):
    return [
        sys.executable, "-B", str(DRIVER),
        "--r", str(radius), "--S", str(gap), "--Re", str(reynolds),
        "--h", str(STEP), "--H", "20", "--Lu", "10",
        "--dt", str(DT), "--snap", "0.1", "--Ttrans", "1800",
        "--nframes", "2400", "--roi", *map(str, ROI),
        "--out", str(output),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--radius", type=float, choices=RADII + (EXTRA_RADIUS,), default=0.5)
    parser.add_argument("--gap", type=float, choices=GAPS, default=4.25)
    parser.add_argument("--re", type=float, choices=REYNOLDS, default=100)
    parser.add_argument("--out", type=Path, default=Path("case.h5"))
    parser.add_argument("--run", action="store_true", help="execute a full simulation")
    args = parser.parse_args()
    cmd = command(args.radius, args.gap, args.re, args.out)
    print(shlex.join(cmd), flush=True)
    if args.run:
        if args.out.exists() or args.out.is_symlink():
            parser.error("Choose a new output path. The driver writes a new HDF5 file.")
        subprocess.run(cmd, check=True)
    else:
        print("Preview only. Use --run for a full simulation.")


if __name__ == "__main__":
    main()
