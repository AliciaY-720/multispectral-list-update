"""prepare_cave_pavia.py - convert the CAVE and Pavia University provider files to .npy.

CAVE: a folder of 31 16-bit grayscale PNGs, one per band (e.g. glass_tiles_ms_01.png ...
glass_tiles_ms_31.png), stacked in file-name order into an H x W x 31 uint16 array.
Pavia University: PaviaU.mat from the UPV/EHU page, variable "paviaU" (610 x 340 x 103),
checked to hold integers in the uint16 range and saved as uint16.

With --compare the result is compared with an existing .npy (prints identical: True/False).

Run from the repository root:
    python -m experiments.prepare_cave_pavia cave <folder>/glass_tiles_ms --out glass_tiles_ms.npy
    python -m experiments.prepare_cave_pavia pavia <folder>/PaviaU.mat --out pavia_university.npy

Needs Pillow (CAVE) and SciPy (Pavia): pip install pillow scipy
"""
import argparse
from pathlib import Path

import numpy as np


def load_cave(folder):
    from PIL import Image
    files = sorted(Path(folder).glob("*.png"))
    if not files:
        raise SystemExit(f"{folder}: no .png files")
    bands = [np.array(Image.open(f)) for f in files]
    if any(b.ndim != 2 for b in bands):
        raise SystemExit("expected single-channel PNGs")
    arr = np.stack(bands, axis=2)
    if arr.dtype != np.uint16:
        raise SystemExit(f"expected 16-bit PNGs, got {arr.dtype}")
    return arr, f"{len(files)} PNG files, first {files[0].name}, last {files[-1].name}"


def load_pavia(path, key="paviaU"):
    from scipy.io import loadmat
    arr = loadmat(path)[key]
    if not np.array_equal(arr, np.round(arr)) or arr.min() < 0 or arr.max() > 65535:
        raise SystemExit("Pavia values are not integers in the uint16 range")
    return arr.astype(np.uint16), f"variable {key}, original dtype {arr.dtype}"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dataset", choices=["cave", "pavia"])
    ap.add_argument("path", help="CAVE band folder or PaviaU.mat")
    ap.add_argument("--out", required=True)
    ap.add_argument("--compare", help="existing .npy to compare with")
    args = ap.parse_args()

    arr, info = load_cave(args.path) if args.dataset == "cave" else load_pavia(args.path)
    arr = np.ascontiguousarray(arr)
    np.save(args.out, arr)
    print(f"{args.out}: shape {arr.shape}, dtype {arr.dtype}, range {arr.min()}-{arr.max()} ({info})")
    if args.compare:
        old = np.load(args.compare)
        print(f"identical to {args.compare}: {old.shape == arr.shape and np.array_equal(old, arr)}")


if __name__ == "__main__":
    main()
