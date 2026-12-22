"""prepare_hyperspectral.py - convert a UT-HSI-301 cube to the uint16 .npy used in the experiments.

Two input formats occur in UT-HSI-301:
  * GeoTIFF (.hdr says "file type = TIFF"), e.g. Forest and Urban: read with tifffile;
  * ENVI Standard raw data (.hdr says "file type = ENVI Standard"), e.g. Suburban, whose
    file name also ends in .tif: band-sequential little-endian int16, read with np.fromfile.
The format is detected from the first bytes of the file (a TIFF starts with II*\\0 or MM\\0*).
Both are arranged as bands x lines x samples.

The script keeps a range of bands, shifts the signed values by a = -min so that they fit in
uint16, checks that subtracting a restores the retained values exactly, and saves an
H x W x C array. It prints the offset a and the background fraction (pixels whose retained
bands are all 0 in the original data).

Run from the repository root:
    python -m experiments.prepare_hyperspectral 20170820_Forest_Final_INT.tif \
        --shape 251,676,846 --bands 0,251 --out data/forest_uint16.npy
    python -m experiments.prepare_hyperspectral 20170820_Urban_Ref_Reg_Subset.tif \
        --shape 301,724,632 --bands 0,251 --out data/suburban_uint16.npy
    python -m experiments.prepare_hyperspectral 20170820_Urban2_INT_Final.tif \
        --shape 301,1315,1109 --bands 0,251 --out data/urban_uint16.npy

--shape is C,H,W from the "bands", "lines" and "samples" fields of the .hdr file; it is
required for raw ENVI data and checked against the array for TIFF files.
"""
import argparse

import numpy as np


def is_tiff(path):
    with open(path, "rb") as f:
        return f.read(4) in (b"II*\x00", b"MM\x00*")


def read_cube(path, shape):
    """Return the cube as bands x lines x samples (C x H x W)."""
    c, h, w = shape
    if is_tiff(path):
        import tifffile                      # pip install tifffile
        arr = np.asarray(tifffile.imread(path))
        if arr.shape != (c, h, w):
            raise SystemExit(f"{path}: TIFF array has shape {arr.shape}, expected {(c, h, w)}")
        return arr, "TIFF"
    raw = np.fromfile(path, dtype="<i2")
    if raw.size != c * h * w:
        raise SystemExit(f"{path}: {raw.size} values, expected {c}*{h}*{w}")
    return raw.reshape(c, h, w), "ENVI raw int16"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("path", help="UT-HSI-301 data file (TIFF or raw ENVI)")
    ap.add_argument("--shape", required=True, help="C,H,W from the .hdr file")
    ap.add_argument("--bands", default="0,251", help="band range to keep, half-open (default 0,251)")
    ap.add_argument("--out", required=True, help="output .npy (H x W x C, uint16)")
    args = ap.parse_args()

    shape = tuple(int(v) for v in args.shape.split(","))
    b0, b1 = (int(v) for v in args.bands.split(","))
    arr, fmt = read_cube(args.path, shape)
    if arr.dtype.kind not in "iu":
        raise SystemExit(f"{args.path}: expected integer data, got {arr.dtype}")
    arr = arr[b0:b1].transpose(1, 2, 0)          # H x W x C

    background = np.all(arr == 0, axis=2)
    offset = max(0, -int(arr.min()))
    if int(arr.max()) + offset > 65535:
        raise SystemExit("shifted values do not fit in 16 bits")
    cube = np.ascontiguousarray((arr.astype(np.int32) + offset).astype(np.uint16))
    assert np.array_equal(cube.astype(np.int32) - offset, arr), "shift is not reversible"

    np.save(args.out, cube)
    print(f"{args.out} ({fmt}): shape {cube.shape}, offset a = {offset}, "
          f"background {background.mean() * 100:.1f}% of pixels, reversible: True")


if __name__ == "__main__":
    main()
