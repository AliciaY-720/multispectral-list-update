"""report_numbers.py - recompute every statistic quoted in the report from results/final.csv.

Run from the repository root:
    python -m experiments.report_numbers results/final.csv > results/report_numbers.txt

Each block is labelled with the report section that quotes it. Only the CSV is
read; the duplicate-spectra percentages of Section 4.3 need the image data and
come from experiments/duplicate_spectra.py instead.

Conventions (same as the report):
  * main 16-channel set = the 28 files whose name starts with "scene", without
    the second view of scene 01 (scene01_position14);
  * main comparison = those 28 scenes + CAVE, Pavia and the full Forest,
    Suburban and Urban images (33 images);
  * the background-free crops are the rows tagged forest-valid / urban-valid;
  * ratio = 2n / compressed bytes; a configuration "wins" when its
    compressed size is smallest.
"""
import argparse
import csv
import statistics as st
from collections import defaultdict

LINS = ["BSQ", "BSQ-vertical", "BIP", "3D Hilbert"]
ALGS = ["MTF", "Timestamp", "MTFE", "Transpose"]
EXTRA_VIEW = "scene01_position14_view01_ms.npy"
OTHERS = [("glass_tiles_ms.npy", ""), ("pavia_university.npy", ""),
          ("forest_uint16.npy", "forest"), ("suburban_uint16.npy", "suburban"),
          ("urban_uint16.npy", "urban")]
CROPS = [("forest_uint16.npy", "forest-valid"), ("urban_uint16.npy", "urban-valid")]
NAMES = {"glass_tiles_ms.npy": "CAVE", "pavia_university.npy": "Pavia",
         "forest": "Forest", "suburban": "Suburban", "urban": "Urban",
         "forest-valid": "Forest-valid", "urban-valid": "Urban-valid"}
THRESHOLD = 9.06   # bits; chosen after looking at the data (Section 4.2)


def load(path):
    images = defaultdict(dict)
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            images[(r["file"], r["tag"])][(r["linearisation"], r["algorithm"])] = r
    return images


def name(key):
    f, tag = key
    return NAMES.get(tag) or NAMES.get(f) or f.split("_position")[0]


def size(r):
    return int(r["compressed_bytes"])


def configs(d):
    return {k: v for k, v in d.items() if k[0] != "-"}


def best(d):
    c = configs(d)
    return min(c, key=lambda k: size(c[k]))


def bound_bytes(d):
    # per-band bound: the estimated (entropy) size of Baseline-perband
    return float(d[("-", "Baseline-perband")]["estimated_bytes"])


def zero(d, lin, alg):
    return float(d[(lin, alg)]["zero_rank_frac"]) * 100


def logc(d, lin, alg):
    return float(d[(lin, alg)]["avg_log2_cost"])


def pct(a, b):
    return (a / b - 1) * 100


def section(title):
    print(f"\n=== {title} ===")


def sixteen(images):
    scenes = {k: d for k, d in images.items()
              if k[0].startswith("scene") and k[0] != EXTRA_VIEW}
    section(f"4.1  16-channel scenes (n = {len(scenes)})")

    counts = defaultdict(int)
    for d in scenes.values():
        counts[best(d)] += 1
    print("best configuration per scene:",
          ", ".join(f"{l} + {a}: {n}" for (l, a), n in sorted(counts.items(), key=lambda x: -x[1])))

    wins = defaultdict(int); bip = defaultdict(int)
    for d in scenes.values():
        for l in LINS:
            a = min(ALGS, key=lambda a: size(d[(l, a)]))
            wins[a] += 1
            bip[a] += l == "BIP"
    print(f"best algorithm in the {4 * len(scenes)} (scene, linearisation) pairs:",
          ", ".join(f"{a}: {wins[a]} (BIP: {bip[a]})" for a in ALGS))

    print("Table 3  mean compression ratio")
    means = {}
    for l in LINS:
        means[l] = {a: st.mean(float(d[(l, a)]["ratio"]) for d in scenes.values()) for a in ALGS}
        print(f"  {l:13s}", "  ".join(f"{a} {means[l][a]:.4f}" for a in ALGS))
    for b in ("Baseline-global", "Baseline-perband"):
        print(f"  {b}: {st.mean(float(d[('-', b)]['ratio']) for d in scenes.values()):.4f}")
    top = {l: max(means[l].values()) for l in LINS}
    ref = top["BSQ-vertical"]
    print("best mean ratio per linearisation, relative to BSQ-vertical:",
          ", ".join(f"{l} {pct(top[l], ref):+.2f}%" for l in LINS))
    print("mean MTF rank-0 fraction:",
          ", ".join(f"{l} {st.mean(zero(d, l, 'MTF') for d in scenes.values()):.2f}%" for l in LINS))

    gG, gP, gB = [], [], []
    for d in scenes.values():
        bb = size(d[best(d)])
        gG.append(pct(size(d[("-", "Baseline-global")]), bb))
        gP.append(pct(size(d[("-", "Baseline-perband")]), bb))
        gB.append(pct(bound_bytes(d), bb))
    for lab, g in (("Baseline-global", gG), ("Baseline-per-band", gP), ("per-band bound", gB)):
        print(f"best configuration vs {lab}: better in {sum(x > 0 for x in g)} of {len(g)}, "
              f"median ratio gain {st.median(g):+.2f}%")

    z = [zero(d, l, "MTF") for d in scenes.values() for l in ("BSQ", "BSQ-vertical")]
    print(f"MTF rank-0 fraction with BSQ / BSQ-vertical: {min(z):.2f}-{max(z):.2f}%")
    zm = [zero(d, best(d)[0], "MTF") for d in scenes.values() if best(d)[1] == "MTF"]
    print(f"scenes won by MTF: {len(zm)}, MTF rank-0 fraction with their best scan "
          f"{min(zm):.2f}-{max(zm):.2f}%")
    for l in LINS:
        v = [logc(d, l, "MTF") for d in scenes.values()]
        print(f"mean log2(r+1) of MTF, {l}: {st.mean(v):.3f} bits")


def others(images):
    section("4.2  other images (Table 4)")
    for key in OTHERS:
        d = images[key]
        b = best(d)
        bb = size(d[b])
        raw = int(d[b]["raw_bytes"])
        print(f"  {name(key):9s} best {b[0]} + {b[1]}: {raw / bb:.4f} | "
              f"global {float(d[('-', 'Baseline-global')]['ratio']):.4f} | "
              f"per-band {float(d[('-', 'Baseline-perband')]['ratio']):.4f} | "
              f"bound {raw / bound_bytes(d):.4f} | best vs bound {pct(bound_bytes(d), bb):+.2f}%")
    for key in OTHERS[1:]:
        d = images[key]
        print(f"  {name(key):9s} BIP+MTF {float(d[('BIP', 'MTF')]['ratio']):.4f} "
              f"vs BSQ+MTF {float(d[('BSQ', 'MTF')]['ratio']):.4f}")
    c = images[OTHERS[0]]
    v = [logc(c, l, "MTF") for l in LINS]
    print(f"  CAVE mean log2(r+1) of MTF: {min(v):.2f}-{max(v):.2f} bits")

    section("4.2  MTF vs Timestamp and the logarithmic cost")
    main = [k for k in images if k[0] != EXTRA_VIEW and k not in CROPS]
    pairs = []
    for k in main + CROPS:
        d = images[k]
        for l in LINS:
            mtf_wins = size(d[(l, "MTF")]) < size(d[(l, "Timestamp")])
            pairs.append((logc(d, l, "MTF"), mtf_wins))
    ok = sum((c < THRESHOLD) == w for c, w in pairs)
    print(f"pairs: {len(pairs)} (main comparison + 2 crops, 4 linearisations each)")
    print(f"threshold {THRESHOLD} bits: 'MTF wins iff cost < threshold' holds in {ok} of {len(pairs)}")
    bestok, bestth = max((sum((c < th) == w for c, w in pairs), th)
                         for th in sorted({round(c, 2) + 0.005 for c, _ in pairs}))
    print(f"best threshold on a 0.01 grid: {bestth:.3f} bits, {bestok} of {len(pairs)}")
    for key, l in ((OTHERS[1], "3D Hilbert"), (OTHERS[3], "3D Hilbert")):
        d = images[key]
        print(f"  {name(key)} {l}: MTF wins = {size(d[(l, 'MTF')]) < size(d[(l, 'Timestamp')])}, "
              f"MTF rank-0 {zero(d, l, 'MTF'):.2f}%")

    agree = 0
    allimgs = [k for k in images]
    for k in allimgs:
        c = configs(images[k])
        agree += min(c, key=lambda q: float(c[q]["avg_log2_cost"])) == best(images[k])
    print(f"lowest mean log cost is also the best configuration on {agree} of {len(allimgs)} images")
    f = images[("forest_uint16.npy", "forest")]
    for l in ("3D Hilbert", "BSQ"):
        r = f[(l, "MTF")]
        print(f"  Forest {l} + MTF: log cost {float(r['avg_log2_cost']):.2f}, "
              f"H0 {float(r['h0_bits']):.2f} bits/symbol, ratio {float(r['ratio']):.4f}, "
              f"rank-0 {float(r['zero_rank_frac']) * 100:.1f}%")


def direction(images):
    section("4.3  scan direction (rank-0 fractions; spectra: see duplicate_spectra.py)")
    for key in (("forest_uint16.npy", "forest-valid"), ("suburban_uint16.npy", "suburban")):
        d = images[key]
        print(f"  {name(key)}: MTF rank-0 BSQ {zero(d, 'BSQ', 'MTF'):.2f}% / "
              f"BSQ-vertical {zero(d, 'BSQ-vertical', 'MTF'):.2f}%")
        for a in ("MTF", "MTFE", "Timestamp"):
            h, v = zero(d, "BSQ", a), zero(d, "BSQ-vertical", a)
            print(f"    {a:9s} rank-0 BSQ {h:.2f}%  BSQ-vertical {v:.2f}%  "
                  f"along - across {abs(h - v):.2f} points  | ratio BSQ "
                  f"{float(d[('BSQ', a)]['ratio']):.4f}  BSQ-vertical "
                  f"{float(d[('BSQ-vertical', a)]['ratio']):.4f}")

    section("4.3  background-free crops")
    for full, crop in ((("forest_uint16.npy", "forest"), ("forest_uint16.npy", "forest-valid")),
                       (("urban_uint16.npy", "urban"), ("urban_uint16.npy", "urban-valid"))):
        for k in (full, crop):
            d = images[k]
            b = best(d)
            print(f"  {name(k):12s} best {b[0]} + {b[1]}: {float(d[b]['ratio']):.4f}")
    for k in (("urban_uint16.npy", "urban"), ("urban_uint16.npy", "urban-valid")):
        d = images[k]
        print(f"  {name(k)} BSQ-vertical:",
              ", ".join(f"{a} {float(d[('BSQ-vertical', a)]['ratio']):.4f}" for a in ALGS))


def advice(images):
    section("4.4  configuration selection (Table 5)")
    scenes = [k for k in images if k[0].startswith("scene") and k[0] != EXTRA_VIEW]
    main = scenes + list(OTHERS)
    for label, keys in (("16-channel", scenes), ("all 33 images", main)):
        ds = [images[k] for k in keys]
        raw = sum(int(d[("-", "Baseline-global")]["raw_bytes"]) for d in ds)

        def report(strategy, bits, chosen):
            agg = raw / sum(size(d[c]) for d, c in zip(ds, chosen))
            mean = st.mean(int(d[c]["raw_bytes"]) / size(d[c]) for d, c in zip(ds, chosen))
            print(f"  {strategy:24s} {bits}  aggregate {agg:.4f}  mean {mean:.4f}")
            return agg, mean

        print(f"{label} ({len(ds)} images)")
        for b in ("Baseline-global", "Baseline-perband"):
            report(b, "-", [("-", b)] * len(ds))
        allc = [(l, a) for l in LINS for a in ALGS]
        fixed = max(allc, key=lambda c: raw / sum(size(d[c]) for d in ds))
        print(f"  fixed configuration (best aggregate in hindsight): {fixed[0]} + {fixed[1]}")
        f = report("Fixed configuration", 0, [fixed] * len(ds))
        a = report("Algorithm selection", 2,
                   [(fixed[0], min(ALGS, key=lambda x: size(d[(fixed[0], x)]))) for d in ds])
        l = report("Linearisation selection", 2,
                   [(min(LINS, key=lambda x: size(d[(x, fixed[1])])), fixed[1]) for d in ds])
        j = report("Joint selection", 4, [best(d) for d in ds])
        p = report("(Baseline-per-band)", "-", [("-", "Baseline-perband")] * len(ds))
        print(f"  gains over fixed (aggregate / mean): algorithm {pct(a[0], f[0]):+.2f}% / "
              f"{pct(a[1], f[1]):+.2f}%, linearisation {pct(l[0], f[0]):+.2f}% / "
              f"{pct(l[1], f[1]):+.2f}%, joint {pct(j[0], f[0]):+.2f}% / {pct(j[1], f[1]):+.2f}%")
        print(f"  joint vs Baseline-per-band (aggregate): {pct(j[0], p[0]):+.2f}%")
    sym = {k: int(images[k][("-", "Baseline-global")]["n_symbols"]) for k in main}
    print(f"  share of Urban in the symbols of the 33 images: "
          f"{sym[('urban_uint16.npy', 'urban')] / sum(sym.values()) * 100:.1f}%")


def overhead(images):
    section("4.5  frequency tables")
    share = {k: int(d[("-", "Baseline-global")]["model_bytes"]) /
             size(d[("-", "Baseline-global")]) * 100 for k, d in images.items()}
    top = max(share, key=share.get)
    rest = max(v for k, v in share.items() if k != top)
    print(f"Baseline-global table share: largest {name(top)} {share[top]:.2f}%, "
          f"largest of the other {len(share) - 1} images {rest:.2f}%")
    for key in (OTHERS[0], ("urban_uint16.npy", "urban-valid"), OTHERS[1],
                ("scene01_position01_view01_ms.npy", "")):
        d = images[key]
        p, g = d[("-", "Baseline-perband")], d[("-", "Baseline-global")]
        print(f"  {name(key):12s} per-band table share {int(p['model_bytes']) / size(p) * 100:.1f}%, "
              f"per-band payload vs global payload "
              f"{pct(int(p['payload_bytes']), int(g['payload_bytes'])):+.1f}%, "
              f"per-band ratio {float(p['ratio']):.4f}")

    section("4.5  running time (16-channel scenes, BSQ, medians, seconds)")
    cols = ["t_lin_s", "t_lu_enc_s", "t_ac_enc_s", "t_ac_dec_s", "t_lu_dec_s", "t_inv_lin_s"]
    scenes = [d for k, d in images.items() if k[0].startswith("scene") and k[0] != EXTRA_VIEW]

    def t(r, c):
        return float(r[c] or 0)

    for a in ALGS + ["Baseline-global", "Baseline-perband"]:
        lin = "-" if a.startswith("Baseline") else "BSQ"
        rows = [d[(lin, a)] for d in scenes]
        stages = ", ".join(f"{c[2:-2]} {st.median(t(r, c) for r in rows):.2f}" for c in cols)
        total = st.median(sum(t(r, c) for c in cols) for r in rows)
        print(f"  {a:17s} total {total:5.1f}  ({stages})")
    for l in LINS:
        print(f"  linearisation {l:13s} {st.median(t(d[(l, 'MTF')], 't_lin_s') for d in scenes):.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("csv", nargs="?", default="results/final.csv")
    images = load(ap.parse_args().csv)
    print(f"{sum(len(d) for d in images.values())} rows, {len(images)} images; "
          f"lossless in every row: {all(r['lossless'] == 'True' for d in images.values() for r in d.values())}")
    sixteen(images)
    others(images)
    direction(images)
    advice(images)
    overhead(images)


if __name__ == "__main__":
    main()
