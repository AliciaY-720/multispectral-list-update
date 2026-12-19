"""run_final.py - final experiment runner for the EECS 6111 project.

For each input cube (H x W x C) and each linearisation x list-update algorithm:
    linearise -> list update -> static arithmetic coding (actual bytes)
    -> arithmetic decoding -> inverse list update -> inverse linearisation
    -> assert the whole cube equals the input (lossless).
Two baselines without list update are also measured with the same coder:
    Baseline-global  : one frequency table for the whole cube
    Baseline-perband : one table per band, sizes summed
Times are recorded separately for each stage, after JIT warm-up.

Run from the repository root. Needs src/mtf_core.py (partner), src/entropy_coding.py,
src/list_update_decoders.py.  Python packages: numpy, numba.

Examples
    python -m experiments.run_final data/scene01_position01_view01_ms.npy --csv results/final.csv
    python -m experiments.run_final data/*.npy glass_tiles_ms.npy pavia_university.npy --csv results/final.csv
    python -m experiments.run_final forest.npy --crop 100,500,200,600 --tag forest-valid --csv results/final.csv
    python -m experiments.run_final Urban.tif --envi 301,724,632 --bands 0,251 --csv results/final.csv

Rows already present in the CSV (same tag/file/linearisation/algorithm) are
skipped, so an interrupted run can simply be restarted.
"""
import argparse
import csv
import os
import time

import numpy as np

from src import mtf_core as C
from src.entropy_coding import encode, decode, compressed_size
from src.list_update_decoders import timestamp_decode, transpose_decode, inverse_order

ALPHABET = 65536
ALGORITHMS = {
    "MTF": (C.mtf_encode, C.mtf_decode),
    "Timestamp": (C.timestamp_encode, timestamp_decode),
    "MTFE": (C.mtfe_encode, C.mtfe_decode),
    "Transpose": (C.transpose_encode, transpose_decode),
}
LINEARISATIONS = ["BSQ", "BSQ-vertical", "BIP", "3D Hilbert"]
FIELDS = ["tag", "file", "H", "W", "C", "offset", "linearisation", "algorithm",
          "n_symbols", "raw_bytes", "h0_bits", "estimated_bytes",
          "header_bytes", "model_bytes", "payload_bytes", "compressed_bytes",
          "ratio", "bits_per_sample", "zero_rank_frac", "avg_log2_cost",
          "t_lin_s", "t_lu_enc_s", "t_ac_enc_s", "t_ac_dec_s", "t_lu_dec_s",
          "t_inv_lin_s", "lossless"]


# ---------------------------------------------------------------- loading
def load_cube(path, envi=None, bands=None, crop=None):
    """Return (cube uint16 H x W x C, offset).  Signed data are shifted by
    -min so that cube - offset restores the original values exactly."""
    if envi:  # raw ENVI BSQ, little-endian int16: envi = (C, H, W)
        c, h, w = envi
        raw = np.fromfile(path, dtype="<i2")
        if raw.size != c * h * w:
            raise ValueError(f"{path}: size {raw.size} != {c}*{h}*{w}")
        arr = raw.reshape(c, h, w).transpose(1, 2, 0)
    else:
        arr = np.load(path)
    if arr.ndim != 3:
        raise ValueError(f"{path}: expected H x W x C, got {arr.shape}")
    if bands:
        arr = arr[:, :, bands[0]:bands[1]]
    if crop:
        y0, y1, x0, x1 = crop
        arr = arr[y0:y1, x0:x1, :]
    offset = 0
    if arr.dtype.kind == "i":
        lo = int(arr.min())
        offset = -lo if lo < 0 else 0
        if int(arr.max()) + offset > 65535:
            raise ValueError("value range does not fit in 16 bits")
        cube = (arr.astype(np.int32) + offset).astype(np.uint16)
        assert np.array_equal(cube.astype(np.int32) - offset, arr)
    else:
        if int(arr.max()) > 65535:
            raise ValueError("values exceed 16 bits")
        cube = arr.astype(np.uint16)
    return np.ascontiguousarray(cube), offset


# ---------------------------------------------------------- linearisation
def linearise(cube, lin):
    """Return (sequence, inverse function back to the H x W x C cube)."""
    h, w, c = cube.shape
    if lin == "BSQ":        # band by band, row-major inside a band
        seq = np.ascontiguousarray(cube.transpose(2, 0, 1)).reshape(-1)
        return seq, lambda s: s.reshape(c, h, w).transpose(1, 2, 0)
    if lin == "BSQ-vertical":   # band by band, column-major inside a band
        seq = np.ascontiguousarray(cube.transpose(2, 1, 0)).reshape(-1)
        return seq, lambda s: s.reshape(c, w, h).transpose(2, 1, 0)
    if lin == "BIP":        # all bands of a pixel, then next pixel
        seq = cube.reshape(-1).copy()
        return seq, lambda s: s.reshape(h, w, c)
    if lin == "3D Hilbert":  # global 3D Hilbert (partner's hilbert3d_order)
        order = C.hilbert3d_order(h, w, c)
        seq = np.ascontiguousarray(cube.reshape(-1)[order])
        return seq, lambda s: inverse_order(s, order, (h, w, c))
    raise ValueError(lin)


# ---------------------------------------------------------------- helpers
def h0(seq):
    return float(C.order0_entropy(seq, ALPHABET)) if seq.size else 0.0


def timed(fn):
    t = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - t


def warmup():
    s = np.random.default_rng(0).integers(0, 50, 5000).astype(np.uint16)
    for enc, dec in ALGORITHMS.values():
        dec(decode(encode(enc(s, ALPHABET))), ALPHABET)
    C.order0_entropy(s, ALPHABET)
    C.hilbert3d_order(8, 8, 8)


def done_keys(path):
    if not os.path.exists(path):
        return set()
    with open(path, newline="") as f:
        return {(r["tag"], r["file"], r["linearisation"], r["algorithm"])
                for r in csv.DictReader(f)}


def write_row(path, row):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            wr.writeheader()
        wr.writerow(row)


def size_fields(blob_sizes, n, h_bits):
    hdr = sum(s["header_bytes"] for s in blob_sizes)
    mod = sum(s["model_bytes"] for s in blob_sizes)
    pay = sum(s["payload_bytes"] for s in blob_sizes)
    tot = sum(s["compressed_bytes"] for s in blob_sizes)
    return dict(n_symbols=n, raw_bytes=2 * n, h0_bits=round(h_bits, 5),
                estimated_bytes=round(n * h_bits / 8), header_bytes=hdr,
                model_bytes=mod, payload_bytes=pay, compressed_bytes=tot,
                ratio=round(2 * n / tot, 5) if tot else 0.0,
                bits_per_sample=round(8 * tot / n, 5) if n else 0.0)


# ------------------------------------------------------------------- main
def run_cube(path, tag, cube, offset, args, done):
    h, w, c = cube.shape
    fname = os.path.basename(path)
    base = dict(tag=tag, file=fname, H=h, W=w, C=c, offset=offset)
    n = cube.size

    # --- baselines (independent of linearisation: no list update) ---
    if (tag, fname, "-", "Baseline-global") not in done:
        seq = np.ascontiguousarray(cube.transpose(2, 0, 1)).reshape(-1)
        blob, te = timed(lambda: encode(seq))
        back, td = timed(lambda: decode(blob))
        ok = bool(np.array_equal(back.reshape(c, h, w).transpose(1, 2, 0), cube))
        assert ok, "Baseline-global round trip failed"
        row = dict(base, linearisation="-", algorithm="Baseline-global",
                   **size_fields([compressed_size(blob)], n, h0(seq)),
                   t_ac_enc_s=round(te, 3), t_ac_dec_s=round(td, 3), lossless=ok)
        write_row(args.csv, row)
        print(f"{fname:34s} {'-':12s} {'Baseline-global':16s} ratio {row['ratio']:.4f}")
        del seq, blob, back
    if (tag, fname, "-", "Baseline-perband") not in done:
        sizes, te, td, ok, hsum = [], 0.0, 0.0, True, 0.0
        for b in range(c):
            band = np.ascontiguousarray(cube[:, :, b]).reshape(-1)
            blob, t1 = timed(lambda: encode(band))
            back, t2 = timed(lambda: decode(blob))
            ok &= bool(np.array_equal(back, band))
            sizes.append(compressed_size(blob))
            te += t1; td += t2; hsum += h0(band) * band.size
        assert ok, "Baseline-perband round trip failed"
        row = dict(base, linearisation="-", algorithm="Baseline-perband",
                   **size_fields(sizes, n, hsum / n),
                   t_ac_enc_s=round(te, 3), t_ac_dec_s=round(td, 3), lossless=ok)
        write_row(args.csv, row)
        print(f"{fname:34s} {'-':12s} {'Baseline-perband':16s} ratio {row['ratio']:.4f}")

    # --- linearisation x list update ---
    for lin in args.linearisations:
        todo = [a for a in args.algorithms if (tag, fname, lin, a) not in done]
        if not todo:
            continue
        (seq, inv), t_lin = timed(lambda: linearise(cube, lin))
        for alg in todo:
            enc, dec = ALGORITHMS[alg]
            ranks, t_lu = timed(lambda: enc(seq, ALPHABET))
            hr = h0(ranks)
            zero = float(np.count_nonzero(ranks == 0)) / n
            cost = float(np.mean(np.log2(ranks.astype(np.float64) + 1.0)))
            blob, t_ace = timed(lambda: encode(ranks))
            del ranks
            dranks, t_acd = timed(lambda: decode(blob))
            rec, t_lud = timed(lambda: dec(dranks, ALPHABET))
            del dranks
            out, t_inv = timed(lambda: inv(rec))
            ok = bool(np.array_equal(out, cube))
            assert ok, f"{fname} {lin} {alg}: decoded cube differs from input"
            row = dict(base, linearisation=lin, algorithm=alg,
                       **size_fields([compressed_size(blob)], n, hr),
                       zero_rank_frac=round(zero, 6), avg_log2_cost=round(cost, 5),
                       t_lin_s=round(t_lin, 3), t_lu_enc_s=round(t_lu, 3),
                       t_ac_enc_s=round(t_ace, 3), t_ac_dec_s=round(t_acd, 3),
                       t_lu_dec_s=round(t_lud, 3), t_inv_lin_s=round(t_inv, 3),
                       lossless=ok)
            write_row(args.csv, row)
            print(f"{fname:34s} {lin:12s} {alg:16s} ratio {row['ratio']:.4f}  "
                  f"(LU {t_lu:.1f}s, AC {t_ace:.1f}+{t_acd:.1f}s)")
            del blob, rec, out
        del seq, inv


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--csv", default="final_results.csv")
    ap.add_argument("--tag", default="", help="label for this run (e.g. forest-valid)")
    ap.add_argument("--linearisations", default=",".join(LINEARISATIONS))
    ap.add_argument("--algorithms", default=",".join(ALGORITHMS))
    ap.add_argument("--envi", help="raw ENVI BSQ int16 input: C,H,W")
    ap.add_argument("--bands", help="keep bands start,stop (e.g. 0,251)")
    ap.add_argument("--crop", help="spatial crop y0,y1,x0,x1")
    args = ap.parse_args()
    args.linearisations = [s.strip() for s in args.linearisations.split(",")]
    args.algorithms = [s.strip() for s in args.algorithms.split(",")]
    for x in args.linearisations:
        if x not in LINEARISATIONS:
            ap.error(f"unknown linearisation {x}")
    for x in args.algorithms:
        if x not in ALGORITHMS:
            ap.error(f"unknown algorithm {x}")
    to_ints = lambda s: tuple(int(v) for v in s.split(",")) if s else None

    warmup()
    done = done_keys(args.csv)
    for path in args.files:
        cube, offset = load_cube(path, to_ints(args.envi), to_ints(args.bands),
                                 to_ints(args.crop))
        print(f"\n{path}: shape {cube.shape}, offset {offset}, "
              f"{cube.size:,} symbols")
        run_cube(path, args.tag, cube, offset, args, done)
        del cube


if __name__ == "__main__":
    main()
