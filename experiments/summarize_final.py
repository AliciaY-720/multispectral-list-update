"""summarize_final.py - turn results/final.csv into the tables used in the report.

Run from the repository root:
    python -m experiments.summarize_final results/final.csv > results/summary.md

Main dataset = the 16-channel files (C == 16), one view per scene:
scene01_position14 is excluded by default (second view of scene01);
use --keep-extra-views to include it.

"Per-band bound" = 16 / per-band entropy, i.e. per-band coding if the 16
frequency tables were free.  It is a reference only, not a measured size.
"""
import argparse
import csv
import statistics as st
from collections import defaultdict

LINS = ["BSQ", "BSQ-vertical", "BIP", "3D Hilbert"]
ALGS = ["MTF", "Timestamp", "MTFE", "Transpose"]
EXTRA_VIEWS = {"scene01_position14_view01_ms.npy"}


def load(path):
    by = defaultdict(dict)
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            key = (r["tag"], r["file"])
            by[key][(r["linearisation"], r["algorithm"])] = r
    return by


def ratio(r):
    return float(r["ratio"])


def pct(a, b):
    return (a / b - 1) * 100


def fmt_range(vals, digits=4):
    return (f"{st.mean(vals):.{digits}f} (median {st.median(vals):.{digits}f}, "
            f"{min(vals):.{digits}f}-{max(vals):.{digits}f})")


def matrix(d):
    out = ["| | " + " | ".join(ALGS) + " |", "|---|" + "---|" * len(ALGS)]
    for lin in LINS:
        out.append(f"| {lin} | " + " | ".join(f"{ratio(d[(lin, a)]):.4f}" for a in ALGS) + " |")
    return out


def baselines(d):
    g = d[("-", "Baseline-global")]
    p = d[("-", "Baseline-perband")]
    bound = 16 / float(p["h0_bits"])
    return ratio(g), ratio(p), bound, int(p["model_bytes"]) / int(p["compressed_bytes"])


def best(d):
    return max(((ratio(d[(l, a)]), l, a) for l in LINS for a in ALGS))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--keep-extra-views", action="store_true")
    args = ap.parse_args()
    by = load(args.csv)

    incomplete = [k for k, d in by.items() if len(d) != 18]
    lossless = all(r["lossless"] == "True" for d in by.values() for r in d.values())
    n_rows = sum(len(d) for d in by.values())
    P = print
    P("# Final results summary\n")
    P(f"- {n_rows} rows, {len(by)} input files, all lossless: {lossless}")
    if incomplete:
        P(f"- incomplete files (not 18 rows): {incomplete}")
    P("- ratio = 16-bit raw size / actual compressed size (header + frequency table + payload)\n")

    main_keys = sorted(k for k, d in by.items() if len(d) == 18
                       and int(next(iter(d.values()))["C"]) == 16
                       and (args.keep_extra_views or k[1] not in EXTRA_VIEWS))
    others = sorted(k for k, d in by.items() if len(d) == 18 and k not in main_keys
                    and k[1] not in EXTRA_VIEWS)

    # ---------------------------------------------------------- main dataset
    P(f"## 16-channel dataset ({len(main_keys)} scenes)\n")
    P("### Mean ratio across scenes (median, min-max)\n")
    P("| | " + " | ".join(ALGS) + " |")
    P("|---|" + "---|" * len(ALGS))
    for lin in LINS:
        cells = [fmt_range([ratio(by[k][(lin, a)]) for k in main_keys]) for a in ALGS]
        P(f"| {lin} | " + " | ".join(cells) + " |")
    g = [baselines(by[k])[0] for k in main_keys]
    p = [baselines(by[k])[1] for k in main_keys]
    b = [baselines(by[k])[2] for k in main_keys]
    P(f"\nBaseline-global: {fmt_range(g)}  ")
    P(f"Baseline-perband (actual): {fmt_range(p)}  ")
    P(f"Per-band bound (tables free): {fmt_range(b)}\n")

    P("### Which configuration is best, per scene\n")
    wins = defaultdict(int)
    for k in main_keys:
        _, l, a = best(by[k])
        wins[(l, a)] += 1
    for (l, a), n in sorted(wins.items(), key=lambda x: -x[1]):
        P(f"- {l} + {a}: best in {n} of {len(main_keys)} scenes")
    alg_wins = defaultdict(int)
    for k in main_keys:
        for lin in LINS:
            alg_wins[max(ALGS, key=lambda a: ratio(by[k][(lin, a)]))] += 1
    P(f"- best algorithm within each (scene, linearisation) pair, {4 * len(main_keys)} pairs: "
      + ", ".join(f"{a} {alg_wins[a]}" for a in ALGS))
    lin_wins = defaultdict(int)
    for k in main_keys:
        for a in ALGS:
            lin_wins[max(LINS, key=lambda l: ratio(by[k][(l, a)]))] += 1
    P(f"- best linearisation within each (scene, algorithm) pair, {4 * len(main_keys)} pairs: "
      + ", ".join(f"{l} {lin_wins[l]}" for l in LINS) + "\n")

    P("### Per scene: best list-update configuration vs baselines\n")
    P("| scene | global | per-band | per-band bound | best LU | config | vs global | vs per-band | vs bound | BSQ-H MTF | BSQ-V MTF |")
    P("|---|---|---|---|---|---|---|---|---|---|---|")
    beat_g = beat_p = beat_b = 0
    for k in main_keys:
        d = by[k]
        gg, pp, bb, _ = baselines(d)
        r, l, a = best(d)
        beat_g += r > gg; beat_p += r > pp; beat_b += r > bb
        P(f"| {k[1].split('_view')[0]} | {gg:.4f} | {pp:.4f} | {bb:.4f} | {r:.4f} | {l} + {a} | "
          f"{pct(r, gg):+.2f}% | {pct(r, pp):+.2f}% | {pct(r, bb):+.2f}% | "
          f"{ratio(d[('BSQ', 'MTF')]):.4f} | {ratio(d[('BSQ-vertical', 'MTF')]):.4f} |")
    n = len(main_keys)
    P(f"\nBest list-update configuration beats: Baseline-global in {beat_g}/{n} scenes, "
      f"Baseline-perband (actual) in {beat_p}/{n}, per-band bound in {beat_b}/{n}.\n")

    # ----------------------------------------------------- other datasets
    for k in others:
        d = by[k]
        r0 = next(iter(d.values()))
        gg, pp, bb, share = baselines(d)
        r, l, a = best(d)
        name = (k[0] + ": " if k[0] else "") + k[1]
        P(f"## {name} ({r0['H']} x {r0['W']} x {r0['C']}, offset {r0['offset']})\n")
        P("\n".join(matrix(d)))
        P(f"\nBaseline-global {gg:.4f}; Baseline-perband {pp:.4f} "
          f"(frequency tables {share * 100:.1f}% of its size); per-band bound {bb:.4f}  ")
        P(f"Best: {l} + {a} {r:.4f} ({pct(r, gg):+.2f}% vs global, {pct(r, pp):+.2f}% vs per-band, "
          f"{pct(r, bb):+.2f}% vs bound)  ")
        P(f"BSQ horizontal vs vertical (MTF): {ratio(d[('BSQ', 'MTF')]):.4f} vs "
          f"{ratio(d[('BSQ-vertical', 'MTF')]):.4f}\n")

    # ---------------------------------------------------------------- timing
    P(f"## Timing, 16-channel scenes (mean seconds per full image, {n} scenes)\n")
    P("| algorithm | list update enc | entropy enc | entropy dec | list update dec | end-to-end enc+dec |")
    P("|---|---|---|---|---|---|")
    def tm(r, f):
        v = r.get(f, "")
        return float(v) if v not in ("", None) else 0.0
    for a in ALGS:
        rs = [by[k][(l, a)] for k in main_keys for l in LINS]
        cols = [st.mean(tm(r, f) for r in rs) for f in
                ("t_lu_enc_s", "t_ac_enc_s", "t_ac_dec_s", "t_lu_dec_s")]
        P(f"| {a} | " + " | ".join(f"{c:.1f}" for c in cols) + f" | {sum(cols):.1f} |")
    for name in ("Baseline-global", "Baseline-perband"):
        rs = [by[k][("-", name)] for k in main_keys]
        e = st.mean(tm(r, "t_ac_enc_s") for r in rs)
        dd = st.mean(tm(r, "t_ac_dec_s") for r in rs)
        P(f"| {name} | - | {e:.1f} | {dd:.1f} | - | {e + dd:.1f} |")


if __name__ == "__main__":
    main()
