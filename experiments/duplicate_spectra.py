"""duplicate_spectra.py - directional repetition statistics of Section 4.3.

For an H x W x C cube it reports
  * the fraction of horizontally / vertically adjacent pixel pairs whose spectra are
    identical in all C bands, counting only pairs in which both pixels are not
    background (background = every band equal to --bg-value);
  * the fraction of adjacent values that differ along x, y and the spectral axis c.

Run from the repository root, e.g.
    python -m experiments.duplicate_spectra data/forest_uint16.npy --bg-value 420
    python -m experiments.duplicate_spectra data/forest_uint16.npy --bg-value 420 --crop 0,413,0,844
    python -m experiments.duplicate_spectra data/suburban_uint16.npy --bg-value 1331

For the uint16 cubes made by prepare_hyperspectral.py, --bg-value is the offset a
(the original no-data value 0 plus a).
"""
import argparse

import numpy as np


def stats(cube, bg_value):
    valid = ~np.all(cube == bg_value, axis=2)
    same_x = np.all(cube[:, 1:] == cube[:, :-1], axis=2)
    same_y = np.all(cube[1:] == cube[:-1], axis=2)
    vx = valid[:, 1:] & valid[:, :-1]
    vy = valid[1:] & valid[:-1]
    return {
        "background": 1 - valid.mean(),
        "identical_x": same_x[vx].mean() if vx.any() else float("nan"),
        "identical_y": same_y[vy].mean() if vy.any() else float("nan"),
        "change_x": (cube[:, 1:] != cube[:, :-1]).mean(),
        "change_y": (cube[1:] != cube[:-1]).mean(),
        "change_c": (cube[..., 1:] != cube[..., :-1]).mean(),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("npy", help="H x W x C uint16 cube")
    ap.add_argument("--bg-value", type=int, required=True)
    ap.add_argument("--crop", help="y0,y1,x0,x1 (half-open), e.g. 0,413,0,844")
    args = ap.parse_args()

    cube = np.load(args.npy)
    if args.crop:
        y0, y1, x0, x1 = (int(v) for v in args.crop.split(","))
        cube = cube[y0:y1, x0:x1]
    s = stats(cube, args.bg_value)
    print(f"{args.npy}{' crop ' + args.crop if args.crop else ''}: shape {cube.shape}, "
          f"background {s['background'] * 100:.2f}%")
    print(f"  identical spectra between non-background neighbours: "
          f"horizontal {s['identical_x'] * 100:.2f}%  vertical {s['identical_y'] * 100:.2f}%")
    print(f"  fraction of adjacent values that differ: x {s['change_x']:.4f}  "
          f"y {s['change_y']:.4f}  c {s['change_c']:.4f}")


if __name__ == "__main__":
    main()
