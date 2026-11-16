# Experiment Findings — 3D Hilbert Traversal and Directional Locality

*EECS 6111 — Advanced Algorithms*
*Research notes · November 15, 2026*

Status labels used below:
**[A]** run on my machine with code in this repository;
**[B]** reported by Zhengwei's pipeline (`default-workspace`), not yet reproduced here;
**[C]** interpretation or hypothesis.

## 1. What was done today

1. Implemented a 3D Hilbert traversal (`src/hilbert3d.py`) in two variants:
   - **Hilbert-raster** — the cube is cut into 16 × 16 × 16 tiles, each tile is read in
     3D Hilbert order, and tiles are visited in raster order (the block-wise design
     discussed with Prof. Kamali in office hours).
   - **Hilbert-global** — the whole (H, W, C) box is embedded in one 2^b Hilbert cube
     and voxels are visited in increasing Hilbert index, skipping padding (this is the
     ordering used in Zhengwei's pipeline).
2. Verified both implementations (Section 2).
3. Compared BIP, BSQ, Hilbert-raster and Hilbert-global under identical MTF conditions
   on 3 scenes × 9 crops × {16-bit, 8-bit} (Section 3).
4. Measured directional exact-change rates on full images of all three datasets
   (Section 4).
5. Reviewed Zhengwei's code (Section 6).

## 2. Verification of the Hilbert traversals [A]

Index → coordinates uses Skilling's algorithm (Skilling, "Programming the Hilbert
curve", 2004). Self-test: `python -m src.hilbert3d`.

| Check | 2³ | 4³ | 8³ | 16³ |
|---|---|---|---|---|
| Visiting order is a permutation | ✓ | ✓ | ✓ | ✓ |
| Every step changes one coordinate by exactly 1 | ✓ | ✓ | ✓ | ✓ |
| Every aligned block of 8^k steps fills a sub-cube of side 2^k | ✓ | ✓ | ✓ | ✓ |
| Steps along (y, x, c) | (1, 2, 4) | (19, 20, 24) | (167, 168, 176) | (1359, 1360, 1376) |

- Morton (Z-order) control **fails** the unit-step check, as expected; this check is what
  separates Hilbert from Morton.
- The 2³ path is the 3-bit reflected Gray code: (0,0,0) → (0,0,1) → (0,1,1) → (0,1,0) →
  (1,1,0) → (1,1,1) → (1,0,1) → (1,0,0). The step counts are uneven at 2³ (the lowest
  bit flips most often); the rotations at larger scales even them out to ≈ 1/3 per axis.
- Exact roundtrip on (32, 32, 16) and (48, 80, 16); the full image (1440, 2160, 16)
  linearizes and inverts in ≈ 0.2 s each.
- **Cross-validation:** my Hilbert-global ordering is *bit-identical* to Zhengwei's
  `hilbert3d_order` on (48, 80, 16), (64, 64, 16) and (32, 48, 16). Two independent
  implementations agree.

**Structure of Hilbert-global.** Because C = 16 and the box starts at the origin, every
aligned 16³ sub-cube of the big curve lies entirely inside the data. The curve visits
each such sub-cube contiguously, so Hilbert-global is *also* a sequence of complete 16³
Hilbert tiles (on (48, 80, 16): 15 tiles, 5 non-unit steps in total). The two variants
differ only in (i) the order of tiles (raster vs. Hilbert) and (ii) the orientation of
the curve inside each tile.

## 3. Traversal comparison on crops [A]

Script: `python -m experiments.compare_traversals <images>`;
output: `results/compare_traversals.csv` (216 rows).

**Setup.** Scenes 21 (position 13), 12 and 23 (position 06); nine 128 × 128 × 16 crops
per scene ({top, mid, bottom} × {left, center, right}); 8-bit = right shift by 8 of the
16-bit data (the quantized image is the new ground truth). Same MTF implementation
(`mtf_encode_fast`), initial list [0, …, 2^bits − 1], no reset inside a crop. MTF decode
was exact for all 216 runs.

**Metrics.** `change` = R / (N − 1), the fraction of adjacent requests that differ
(rank 0 ⇔ no change, so this is the first-order quantity of the run lemma).
`pred` = a_y·p_y + a_x·p_x + a_c·p_c + a_jump·p_jump, where p_* are data-only change
rates (Section 4) and a_* the traversal's step mix. `cost|chg` = mean log2(rank + 1)
over nonzero ranks. C1 = mean log2(rank + 1). None of these is a compressed file size.

### 8-bit (means over 9 crops)

| Scene | p_y / p_x / p_c | Traversal | change | pred | cost\|chg | C1 | MTF H0 | raw H0 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 21 | 0.664 / 0.634 / 0.945 | BIP | 0.938 | 0.938 | 4.042 | 3.831 | 5.754 | 5.463 |
| | | BSQ | **0.635** | 0.635 | **3.502** | **2.348** | **4.444** | |
| | | Hilbert-raster | 0.754 | 0.748 | 3.778 | 2.951 | 5.182 | |
| | | Hilbert-global | 0.749 | 0.748 | 3.793 | 2.945 | 5.180 | |
| 12 | 0.307 / 0.309 / 0.994 | BIP | 0.993 | 0.993 | 3.938 | 3.916 | 4.038 | 5.357 |
| | | BSQ | **0.313** | 0.313 | **2.344** | **0.828** | **2.100** | |
| | | Hilbert-raster | 0.543 | 0.539 | 2.354 | 1.348 | 3.154 | |
| | | Hilbert-global | 0.539 | 0.537 | 2.357 | 1.342 | 3.144 | |
| 23 | 0.609 / 0.576 / 0.980 | BIP | 0.973 | 0.973 | 3.924 | 3.830 | 5.585 | 5.586 |
| | | BSQ | **0.579** | 0.579 | **2.936** | **1.719** | **3.734** | |
| | | Hilbert-raster | 0.731 | 0.723 | 3.225 | 2.409 | 4.665 | |
| | | Hilbert-global | 0.725 | 0.722 | 3.241 | 2.400 | 4.658 | |

### 16-bit (means over 9 crops)

| Scene | p_y / p_x / p_c | Traversal | change | cost\|chg | C1 | MTF H0 | raw H0 |
|---|---|---|---:|---:|---:|---:|---:|
| 21 | 0.937 / 0.935 / 0.984 | BIP | 0.985 | 9.678 | 9.532 | 11.804 | 11.207 |
| | | BSQ | **0.935** | **9.116** | **8.401** | **11.058** | |
| | | Hilbert-raster | 0.953 | 9.834 | 9.322 | 11.731 | |
| | | Hilbert-global | 0.953 | 9.823 | 9.305 | 11.728 | |
| 12 | 0.990 / 0.991 / 1.000 | BIP | 1.000 | 11.259 | 11.259 | 13.208 | 13.050 |
| | | BSQ | **0.991** | **8.811** | **8.735** | **11.337** | |
| | | Hilbert-raster | 0.994 | 10.654 | 10.594 | 12.991 | |
| | | Hilbert-global | 0.994 | 10.515 | 10.453 | 12.961 | |
| 23 | 0.996 / 0.996 / 1.000 | BIP | 1.000 | 11.442 | 11.441 | 13.564 | 13.206 |
| | | BSQ | **0.996** | **10.331** | **10.287** | **12.917** | |
| | | Hilbert-raster | 0.997 | 11.276 | 11.247 | 13.528 | |
| | | Hilbert-global | 0.997 | 11.270 | 11.241 | 13.533 | |

### Observations

1. **[A] The first-order prediction is accurate.** `pred` (computed only from the data's
   three directional change rates and the traversal's step mix) matches the measured
   change rate within 0.008 in every case.
2. **[A] Ranking BSQ < Hilbert < BIP** (lower is better for change, C1 and MTF H0) holds
   in every scene at both bit depths. It follows the fraction of steps taken along the
   spectral axis: ≈ 0 for BSQ, ≈ 1/3 for Hilbert, 15/16 for BIP.
3. **[A] Tile order barely matters.** Hilbert-raster and Hilbert-global differ by at most
   0.03 bits in MTF H0. Inter-tile jumps are ≈ 1 in 4096 steps, and the MTF list is not
   reset between tiles.
4. **[A/C] At 8 bits, BSQ's advantage is mostly first-order.** On scene 12, cost|chg is
   2.344 (BSQ) vs. 2.354 (Hilbert): when a change happens it costs about the same; BSQ
   wins by having fewer changes (0.313 vs. 0.539). At 16 bits cost|chg differs more, but
   with a 65,536-symbol alphabet and 262,144 samples per crop the first occurrences
   (cold start) are mixed in; not interpreted yet.
5. **[A] At 16 bits, MTF H0 exceeds raw H0** for BIP and both Hilbert variants on all
   three scenes; only BSQ is below raw H0. MTF does not help unless the traversal
   produces enough exact repetition.

## 4. Directional exact-change rates across datasets [A]

p_y, p_x, p_c = fraction of grid-adjacent pairs along that axis whose values differ
(`neighbor_change_rates`, full images). A small p means exact repeats are common along
that axis, which is what MTF rewards (rank 0).

**Native bit depth:**

| Image | Shape, range | p_y | p_x | p_c |
|---|---|---:|---:|---:|
| scene01_position01 | 1440×2160×16 | 0.992 | 0.992 | 1.000 |
| scene12_position06 | 1440×2160×16 | 0.992 | 0.992 | 1.000 |
| scene21_position13 | 1440×2160×16 | 0.973 | 0.971 | 0.996 |
| scene23_position06 | 1440×2160×16 | 0.990 | 0.989 | 1.000 |
| CAVE glass_tiles | 512×512×31, 0–63155 | 0.998 | 0.998 | 0.998 |
| Pavia University | 610×340×103, 0–8000 | 0.996 | 0.996 | 0.985 |

**8-bit**, two definitions of the 8-bit ground truth:
shift = `x >> 8`; scaled = `round(255·x / max(x))` with one scale for all channels
(per-channel scaling was avoided because it would change cross-channel equality).

| Image | shift p_y / p_x / p_c | scaled p_y / p_x / p_c | Spectral vs. spatial |
|---|---|---|---|
| Our dataset (scene01) | 0.594 / 0.597 / 0.974 | 0.594 / 0.597 / 0.979 | much worse |
| CAVE glass_tiles | 0.673 / 0.717 / 0.655 | 0.680 / 0.724 / 0.661 | slightly better |
| Pavia University | 0.463 / 0.472 / 0.127 | 0.887 / 0.892 / 0.597 | much better |

- The ordering of p_c relative to p_y, p_x is the same under both definitions.
- Pavia's absolute values change a lot because its range is only 0–8000 (≈ 13 bits):
  the shift leaves 32 levels, scaling gives 256. Scaled numbers should be used for
  cross-dataset statements.
- Scaled Pavia also has the worst spatial rates of the three (≈ 0.89), plausibly because
  it is a 1.3 m urban remote-sensing scene with fine spatial detail.

## 5. Cross-dataset picture [B] + [C]

MTF-rank H0 in bits per sample, full images, native bit depth, from Zhengwei's
`results_all.csv` (entropy estimates, not file sizes; not yet reproduced):

| Image | raw H0 | BSQ | BIP | 3D Hilbert (global) |
|---|---:|---:|---:|---:|
| scene01_position01 | 14.106 | **14.032** | 14.537 | 14.212 |
| CAVE glass_tiles | 13.964 | 13.991 | 14.269 | **13.823** |
| Pavia University | 11.653 | 11.550 | 11.481 | **11.048** |

Across all 8 scenes of our dataset in that file, BSQ < Hilbert < BIP, consistent with
Section 3.

**[C] Interpretation.** The position of the spectral axis relative to the spatial axes
(Section 4) predicts the direction of every result above:

- our dataset — spectral much worse → BSQ wins, Hilbert in the middle;
- CAVE — spectral slightly better → Hilbert slightly ahead;
- Pavia — spectral much better → Hilbert clearly ahead, and BIP (almost all spectral
  steps) also beats BSQ.

A physical reading: Pavia's ROSIS bands are narrow and densely spaced (commonly described
as ≈ 4 nm apart; to be verified), CAVE has 31 bands at 10 nm over 400–700 nm, and our 16
channels come from combinations of illuminations and RGB camera responses with broad,
irregular, overlapping responses and different gains. Reflectance spectra are smooth, so
the denser the sampling, the more often adjacent channels coincide exactly.

**Limits of this claim.**
- Three datasets are evidence, not a theorem.
- At native bit depth all p are close to 1 and the first-order differences are small
  (≈ 1% on Pavia, none on CAVE), yet Hilbert still wins there. Those gains must come
  mostly from the second-order part (values recently seen even if not identical to the
  previous one, i.e. short reuse distances). This is not measured yet.
- Section 5 numbers are at native bit depth and Section 4 rates partly at 8 bits; a
  traversal comparison on CAVE/Pavia at the same bit depth is still missing.
- Bit depth and value range differ across datasets (Pavia ≈ 13 bits).

## 6. Review of Zhengwei's code (`default-workspace`, Nov 15)

Useful and verified: full-image Numba pipeline; 3D Hilbert (global) — identical to mine;
CAVE and Pavia results; Transpose encoder; dashboard; the observation that a per-band
entropy baseline is ≈ 3.5% better than the global one.

Issues to fix or state correctly before presenting:
1. **Timestamp.** The first version called `mtf_encode`; the updated version orders
   symbols by last-access time, which is MTF again (outputs are identical on every test).
   Class definition: on a repeated request, move x in front of the first item that was
   requested at most once since x's previous request; no move on the first request.
   Hand check with list [A, B, C] and requests A, B, A, B: MTF ranks 0, 1, 1, 1;
   Timestamp ranks 0, 1, 0, 1. A verified reference implementation exists
   (`timestamp_reference.py`, encode/decode, matches a literal transcription of the rule
   on 300 random sequences, differs from MTF on some of them).
2. **"Compression ratio"** is 16 / H0 (`compressed_bytes = N·H0/8`): an entropy estimate.
   To be labelled "entropy-estimated ratio"; no entropy coder yet.
3. **"Lossless"** checks MTF decoding of the first 2 M symbols only; Transpose and MTFE
   have no decoder; inverse traversal and entropy decoding are not exercised.
4. **MTFE** is implemented as "MTF with escape"; check the definition in
   Kamali & López-Ortiz (DCC 2014).
5. **"Spectral dimension is uncorrelated"** is contradicted by the report's own mean
   adjacent-band correlation r = 0.873. The supported statement is that exact equality
   along the spectral axis is rare (Section 4).
6. **Baseline fairness.** Her per-band baseline estimate (≈ 1.180) is higher than the best
   BSQ + MTF on our dataset (≈ 1.168). On our dataset MTF does not yet beat a per-band
   entropy baseline; this should be stated in the presentation.

## 7. Next steps

Before the presentation (Nov 16, then code freeze):
- Add the Timestamp reference to `src/` and run it on the 8-bit crops (≈ 2 s per crop;
  at 16 bits the O(position) scan is too slow in pure Python).
- Reproduce one of Zhengwei's full-image rows (scene01) on this machine.
- Figures for slides: the directional-rate table (Section 4) and one traversal
  comparison chart (Section 3).

After the presentation:
- Real entropy coder (canonical Huffman or arithmetic) with headers; full roundtrip.
- Per-band entropy baseline.
- Traversal comparison on CAVE and Pavia at a common bit depth.
- Measure the second-order part (reuse-distance distribution) to explain the native
  bit-depth results.
- Optional: tile ordering that joins the exit of one tile to the entry of the next.
