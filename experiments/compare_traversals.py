"""
Compare four traversals of the same multispectral crops under MTF and Timestamp.

Research note
-------------
Question: how does the traversal of an (H, W, C) cube change the locality of
the request sequence seen by Move-to-Front?

Traversals (all exact bijections, verified on every crop):
  BIP             pixel-major: all 16 channels of a pixel, then the next pixel
  BSQ             band-major: one whole channel, then the next channel
  Hilbert-raster  16^3 tiles, 3D Hilbert inside each tile, tiles in raster order
                  (the block-wise design discussed with Kamali)
  Hilbert-global  the whole box embedded in one 3D Hilbert curve; this is also
                  a sequence of 16^3 Hilbert tiles, but the tiles are visited in
                  Hilbert order (identical to the partner's ordering)

List-update algorithms:
  MTF        src.list_update.mtf_encode_fast / mtf_decode_fast
  Timestamp  src.timestamp.timestamp_encode / timestamp_decode (class definition)
  Timestamp scans the list up to the requested position, so it is only run for
  bit depths <= --ts-max-bits (default 10); 16-bit runs use MTF only.

Controlled variables: same crops, same bit depth (right shift of the 16-bit
data, i.e. the quantised image is the new ground truth), same initial list
[0, 1, ..., 2^bits - 1] for both algorithms, and the list is never reset inside
a crop.

Metrics per (crop, bit depth, traversal):
  raw_h0          zero-order entropy of the values themselves (order-free baseline)
  rank_h0         zero-order entropy of the rank stream (MTF or Timestamp)
  c1              mean log2(rank + 1)
  change_rate     R / (N - 1), R = #{t : s[t] != s[t-1]}   (run lemma: rank 0 <=> no change)
  pred_change     a_y*p_y + a_x*p_x + a_c*p_c + a_jump*p_jump, where
                    p_y, p_x, p_c = fraction of grid-adjacent pairs along an axis
                          that differ (a property of the DATA only),
                    a_* = fraction of steps the traversal takes along that axis
                          (a property of the TRAVERSAL only), and
                    p_jump = fraction of differing pairs at the traversal's
                          non-unit steps (measured on the traversal itself).
                  An approximation, not an identity: the adjacent pairs a
                  traversal visits are not a uniform sample of all pairs along
                  an axis.
  cost_given_nonzero  mean log2(rank + 1) over ranks > 0, so that
                  c1 = frac_nonzero * cost_given_nonzero.
                  For MTF, rank > 0 exactly when the value changes, so this is
                  also the mean cost per change. For Timestamp it is NOT: a
                  repeated value can still have a nonzero rank, so
                  frac_nonzero can exceed change_rate.
  exact           decoding the rank stream reproduces the sequence (skip with --no-verify)

None of these numbers is a compressed file size; there is no entropy coder yet.

Usage (from the repository root):
  python -m experiments.compare_traversals data/scene21_position13_view01_ms.npy \
      data/scene12_position06_view01_ms.npy --crop-size 128 --depths 16 8 \
      --algorithms MTF Timestamp
"""

from __future__ import annotations

import argparse
import csv
import os
import time

import numpy as np

from src.hilbert3d import (hilbert3d_delinearize, hilbert3d_global_delinearize,
                           hilbert3d_global_linearize, hilbert3d_linearize,
                           neighbor_change_rates)
from src.list_update import mtf_decode_fast, mtf_encode_fast
from src.metrics import empirical_entropy
from src.timestamp import timestamp_decode, timestamp_encode

ALGORITHMS = {
    "MTF": (mtf_encode_fast, mtf_decode_fast),
    "Timestamp": (timestamp_encode, timestamp_decode),
}


# ---------------------------------------------------------------------------
# Traversals: name -> (linearize, delinearize)
# ---------------------------------------------------------------------------

TRAVERSALS = {
    "BIP": (lambda d: d.reshape(-1),
            lambda s, shape: s.reshape(shape)),
    "BSQ": (lambda d: d.transpose(2, 0, 1).reshape(-1),
            lambda s, shape: s.reshape(shape[2], shape[0], shape[1]).transpose(1, 2, 0)),
    "Hilbert-raster": (hilbert3d_linearize, hilbert3d_delinearize),
    "Hilbert-global": (hilbert3d_global_linearize, hilbert3d_global_delinearize),
}


def step_mix(name: str, shape: tuple[int, int, int]) -> tuple[dict[str, float], np.ndarray]:
    """Fractions of steps along y / x / c / jump, plus a boolean mask of jumps.

    Obtained by linearizing an array that holds each cell's own flat index:
    the output is then the visiting order itself.
    """
    lin, _ = TRAVERSALS[name]
    order = lin(np.arange(int(np.prod(shape))).reshape(shape))
    yxc = np.stack(np.unravel_index(order, shape), axis=1)
    d = np.abs(np.diff(yxc, axis=0))
    unit = d.sum(axis=1) == 1
    n = len(d)
    mix = {"y": float((unit & (d[:, 0] == 1)).sum() / n),
           "x": float((unit & (d[:, 1] == 1)).sum() / n),
           "c": float((unit & (d[:, 2] == 1)).sum() / n),
           "jump": float((~unit).sum() / n)}
    return mix, ~unit


# ---------------------------------------------------------------------------
# Crops
# ---------------------------------------------------------------------------

def crop_origins(H: int, W: int, size: int) -> list[tuple[str, int, int]]:
    """Nine fixed crops: {top, mid, bottom} x {left, center, right}."""
    rows = {"top": 0, "mid": (H - size) // 2, "bottom": H - size}
    cols = {"left": 0, "center": (W - size) // 2, "right": W - size}
    return [(f"{r}-{c}", y, x) for r, y in rows.items() for c, x in cols.items()]


# ---------------------------------------------------------------------------
# One measurement
# ---------------------------------------------------------------------------

def measure(crop: np.ndarray, name: str, bits: int, rates: dict[str, float],
            verify: bool, algorithm: str = "MTF") -> dict:
    lin, delin = TRAVERSALS[name]
    seq = lin(crop)
    assert np.array_equal(delin(seq, crop.shape), crop), f"{name} is not invertible"

    encode, decode = ALGORITHMS[algorithm]
    t0 = time.perf_counter()
    ranks = np.asarray(encode(seq, 1 << bits), dtype=np.int64)
    encode_s = time.perf_counter() - t0

    exact = None
    if verify:
        exact = bool(np.array_equal(np.asarray(decode(ranks, 1 << bits)), seq))

    cost = np.log2(ranks + 1.0)
    nonzero = ranks > 0

    mix, jump_mask = step_mix(name, crop.shape)
    differs = seq[1:] != seq[:-1]
    p_jump = float(differs[jump_mask].mean()) if jump_mask.any() else 0.0
    pred = (mix["y"] * rates["y"] + mix["x"] * rates["x"]
            + mix["c"] * rates["c"] + mix["jump"] * p_jump)

    return {
        "traversal": name,
        "algorithm": algorithm,
        "raw_h0": empirical_entropy(seq),
        "rank_h0": empirical_entropy(ranks),
        "c1": float(cost.mean()),
        "change_rate": float(differs.mean()),
        "pred_change": pred,
        "cost_given_nonzero": float(cost[nonzero].mean()) if nonzero.any() else 0.0,
        "frac_nonzero": float(nonzero.mean()),
        "a_y": mix["y"], "a_x": mix["x"], "a_c": mix["c"], "a_jump": mix["jump"],
        "unique": int(np.unique(seq).size),
        "encode_s": encode_s,
        "exact": exact,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("images", nargs="+", help="(H, W, 16) uint16 .npy files")
    ap.add_argument("--crop-size", type=int, default=128,
                    help="spatial crop side, a multiple of 16 (default 128)")
    ap.add_argument("--depths", type=int, nargs="+", default=[16, 8])
    ap.add_argument("--crops", type=int, default=9, help="use the first K of the 9 crops")
    ap.add_argument("--algorithms", nargs="+", default=["MTF"], choices=list(ALGORITHMS))
    ap.add_argument("--ts-max-bits", type=int, default=10,
                    help="run Timestamp only for bit depths <= this (default 10)")
    ap.add_argument("--no-verify", action="store_true", help="skip the decode check")
    ap.add_argument("--out", default="results/compare_traversals.csv")
    args = ap.parse_args()

    if args.crop_size % 16:
        ap.error("--crop-size must be a multiple of 16")

    rows = []
    for path in args.images:
        image = np.load(path)
        assert image.ndim == 3 and image.shape[2] == 16 and image.dtype == np.uint16, \
            f"{path}: expected (H, W, 16) uint16, got {image.shape} {image.dtype}"
        scene = os.path.basename(path).replace("_view01_ms.npy", "")
        H, W, _ = image.shape

        for label, y0, x0 in crop_origins(H, W, args.crop_size)[:args.crops]:
            raw = image[y0:y0 + args.crop_size, x0:x0 + args.crop_size, :]
            for bits in args.depths:
                crop = np.right_shift(raw, 16 - bits)
                rates = neighbor_change_rates(crop)
                for algorithm in args.algorithms:
                    if algorithm == "Timestamp" and bits > args.ts_max_bits:
                        continue
                    for name in TRAVERSALS:
                        r = measure(crop, name, bits, rates, not args.no_verify, algorithm)
                        r.update(scene=scene, crop=label, bits=bits,
                                 p_y=rates["y"], p_x=rates["x"], p_c=rates["c"])
                        rows.append(r)
                print(f"{scene} {label:>13} {bits:>2}-bit  done")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fields = ["scene", "crop", "bits", "algorithm", "traversal", "unique", "p_y", "p_x", "p_c",
              "a_y", "a_x", "a_c", "a_jump", "change_rate", "pred_change",
              "frac_nonzero", "cost_given_nonzero", "c1", "raw_h0", "rank_h0",
              "encode_s", "exact"]
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(r[k], 5) if isinstance(r[k], float) else r[k]) for k in fields})
    print(f"\nWrote {len(rows)} rows to {args.out}")

    # Summary: mean over crops for each (scene, bit depth, algorithm, traversal).
    # `change` and `pred` depend only on the traversal, not on the algorithm.
    print("\nMeans over crops.  p_* : data change rates;  lower H0 / C1 / change = more locality")
    for scene in dict.fromkeys(r["scene"] for r in rows):
        for bits in args.depths:
            sel = [r for r in rows if r["scene"] == scene and r["bits"] == bits]
            p = {k: np.mean([r[k] for r in sel]) for k in ("p_y", "p_x", "p_c")}
            print(f"\n{scene}  {bits}-bit   p_y={p['p_y']:.3f}  p_x={p['p_x']:.3f}  p_c={p['p_c']:.3f}")
            print(f"  {'algorithm':10} {'traversal':15} {'change':>7} {'pred':>7} {'nonzero':>7} {'cost|nz':>8} "
                  f"{'C1':>7} {'rank H0':>7} {'raw H0':>7} {'exact':>6}")
            for algorithm in args.algorithms:
                for name in TRAVERSALS:
                    t = [r for r in sel if r["traversal"] == name and r["algorithm"] == algorithm]
                    if not t:
                        continue
                    m = lambda k: np.mean([r[k] for r in t])
                    ex = all(r["exact"] for r in t) if t[0]["exact"] is not None else "skip"
                    print(f"  {algorithm:10} {name:15} {m('change_rate'):7.3f} {m('pred_change'):7.3f} "
                          f"{m('frac_nonzero'):7.3f} {m('cost_given_nonzero'):8.3f} {m('c1'):7.3f} {m('rank_h0'):7.3f} "
                          f"{m('raw_h0'):7.3f} {str(ex):>6}")


if __name__ == "__main__":
    main()
