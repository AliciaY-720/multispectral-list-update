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
5. Recovered the spectral information of our own 16 channels (Section 6).
6. Implemented Timestamp as defined in class and compared it with MTF (Section 7).
7. Reviewed Zhengwei's code (Section 8).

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
`pred` = a_y·p_y + a_x·p_x + a_c·p_c + a_jump·p_jump, where p_y, p_x, p_c are
data-only change rates (Section 4), a_* the traversal's step mix, and p_jump the change
rate measured at the traversal's own non-unit steps (so `pred` is not purely data-based;
this matters for BIP, where 1 step in 16 is a jump from the last channel of one pixel to
the first channel of the next). `cost|nz` (`cost_given_nonzero`) = mean log2(rank + 1)
over nonzero ranks, so C1 = (fraction of nonzero ranks) × cost|nz. For MTF a rank is
nonzero exactly when the value changes, so cost|nz is also the mean cost per change; for
Timestamp it is not (Section 7). C1 = mean log2(rank + 1). None of these is a compressed
file size.

*Correction (Nov 15, evening): this column was first called `cost|chg` /
`cost_on_change`; renamed because it is conditioned on a nonzero rank, not on a change.
The values in the tables are unchanged.*

### 8-bit (means over 9 crops)

| Scene | p_y / p_x / p_c | Traversal | change | pred | cost\|nz | C1 | MTF H0 | raw H0 |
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

| Scene | p_y / p_x / p_c | Traversal | change | cost\|nz | C1 | MTF H0 | raw H0 |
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

1. **[A] The first-order directional model is a close approximation.** On scene averages
   `pred` is within 0.008 of the measured change rate; over individual crops (MTF runs)
   the mean absolute error is ≈ 0.0013 and the maximum ≈ 0.013. It is an approximation,
   not an identity: the adjacent pairs a traversal visits are not a uniform sample of all
   pairs along an axis, and the jump term is measured on the traversal itself.
2. **[A] Ranking BSQ < Hilbert < BIP** (lower is better for change, C1 and MTF H0) holds
   in every scene at both bit depths. It follows the fraction of steps taken along the
   spectral axis: ≈ 0 for BSQ, ≈ 1/3 for Hilbert, 15/16 for BIP.
3. **[A] The two Hilbert layouts give similar results on average.** Scene averages of MTF
   H0 differ by at most 0.03 bits; individual crops differ by up to ≈ 0.04 bits at 8 bits
   and ≈ 0.14 bits at 16 bits. The two variants differ in both tile order and the
   orientation of the curve inside each tile (Section 2), so this experiment does **not**
   isolate the effect of tile order; that would need a fixed in-tile orientation with only
   the tile order changed.
4. **[A/C] At 8 bits, BSQ's advantage is mostly first-order.** On scene 12 (MTF), cost|nz
   is 2.344 (BSQ) vs. 2.354 (Hilbert): when a change happens it costs about the same; BSQ
   wins by having fewer changes (0.313 vs. 0.539). At 16 bits cost|nz differs more, but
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
channels are combinations of 7 light sources and the camera's RGB responses, with broad,
irregular, overlapping responses and different gains (Section 6). Reflectance spectra are
smooth, so the denser and narrower the sampling, the more often adjacent channels
coincide exactly.

**Limits of this claim.**
- Three datasets are evidence, not a theorem.
- At native bit depth all p are close to 1 and the first-order differences are small
  (≈ 1% on Pavia, none on CAVE), yet Hilbert still wins there. Those gains must come
  mostly from the second-order part (values recently seen even if not identical to the
  previous one, i.e. short reuse distances). This is not measured yet.
- Section 5 numbers are at native bit depth and Section 4 rates partly at 8 bits; a
  traversal comparison on CAVE/Pavia at the same bit depth is still missing.
- Bit depth and value range differ across datasets (Pavia ≈ 13 bits).

## 6. Spectral information of our 16 channels [A]

Recovered from the old computer of the ICCV 2025 project.

**Files.**
- 7 light-source spectra (narrow peaks at roughly 420, 445, 475, 505, 540, 590 and
  650 nm; the 540 and 590 nm sources are broad and weak). The stored "original" curves
  contain a linear ramp from 1 to 0 over 0–300 nm, which looks like a file-format
  artefact; it lies outside the 380–730 nm interpolation range and does not affect the
  interpolated curves.
- `interpolated_results.npy`, shape (16, 36): the 16 channel response curves, read from
  `c00.csv` … `c15.csv` and interpolated onto 380–730 nm in 10 nm steps. Each curve is
  stored normalized to a maximum of ≈ 1.

**How the channels arise.** Candidate channels are products of a light source spectrum
and one of the camera's RGB sensitivities; 16 of them were selected. This explains why
some curves are single-peaked and others are broad or multi-peaked.

**Measured properties of the 16 curves.**

| Channels | Peak wavelengths (nm) | Half-maximum width |
|---|---|---|
| C00–C11 | 400, 420, 450, 470, 510, 530, 550, 590, 640, 660, 690, 710 | 40–90 nm |
| C12–C15 | 680, 520, 630, 530 (not ordered) | 200–320 nm |

- C00–C11 progress from short to long wavelengths; neighbouring peaks are 20–50 nm
  apart. C12–C15 are broadband, closer to RGB responses.
- Cosine similarity of adjacent curves (C_i, C_{i+1}): 0.76–0.99, mean 0.91. This is
  inflated by a common floor of ≈ 0.1–0.2 present in every curve.

**Why similar shapes do not give equal values.** (i) Neighbouring channels integrate
different parts of the spectrum (peaks 20–50 nm apart, versus ≈ 4 nm for Pavia);
(ii) the curves above are normalized, but the real channels have different gains and
exposures, so even proportional signals rarely coincide as integers. Hence high shape
similarity (cosine 0.91) and high Pearson correlation coexist with p_c ≈ 0.98 at 8 bits.
MTF rewards exact equality only.

**Caveat.** The mapping between these 16 curves and the channel indices of the published
`.npy` files has not been checked against the final image-generation code. Use the curves
for qualitative statements (broad, overlapping, irregularly spaced), not for claims about a
specific index.

## 7. Timestamp versus MTF [A]

**Implementation.** `src/timestamp.py`, following the class definition: on the first
request x does not move; on a later request, x is inserted in front of the first item
(from the head) that was requested 0 or 1 times since x's previous request; if there is
none, x does not move. Constant-time test: y qualifies iff the time of y's second-to-last
request is earlier than x's previous request. Initial list [0, …, 2^bits − 1], same as MTF.

**Verification** (`python -m src.timestamp`): hand cases with list [A, B, C] —
A,B,A,B → 0,1,0,1 (MTF: 0,1,1,1); A,B,B,A → 0,1,1,1 (MTF: 0,1,0,1);
C,A,B,A,C → 2,0,1,0,2 (MTF: 2,1,2,1,2). Matches a literal transcription of the rule on
300 random sequences, decodes exactly, and differs from MTF on some inputs.

**Experiment.** Same 3 scenes × 9 crops of 128 × 128 × 16, 8-bit (right shift), same four
traversals; output `results/compare_traversals_8bit_ts.csv`. Timestamp is only run at
8 bits: it scans the list up to the requested position, which is too slow in pure Python
for a 65,536-symbol alphabet. All 216 runs decode exactly.

Means over 9 crops (rank H0 / C1; lower is better):

| Scene | Traversal | MTF rank H0 | TS rank H0 | MTF C1 | TS C1 | MTF cost\|nz | TS cost\|nz |
|---|---|---:|---:|---:|---:|---:|---:|
| 21 | BIP | 5.754 | **5.596** | 3.831 | **3.532** | 4.042 | 4.065 |
| | BSQ | **4.444** | 4.630 | **2.348** | 2.502 | 3.502 | 3.488 |
| | Hilbert-raster | **5.182** | 5.318 | **2.951** | 3.115 | 3.778 | 3.820 |
| | Hilbert-global | **5.180** | 5.318 | **2.945** | 3.108 | 3.793 | 3.826 |
| 12 | BIP | **4.038** | 4.805 | 3.916 | **3.575** | 3.938 | 3.718 |
| | BSQ | **2.100** | 2.406 | **0.828** | 1.012 | 2.344 | 2.361 |
| | Hilbert-raster | **3.154** | 3.677 | **1.348** | 1.764 | 2.354 | 2.339 |
| | Hilbert-global | **3.144** | 3.659 | **1.342** | 1.747 | 2.357 | 2.337 |
| 23 | BIP | 5.585 | **5.578** | 3.830 | **3.498** | 3.924 | 3.660 |
| | BSQ | **3.734** | 4.115 | **1.719** | 2.000 | 2.936 | 3.019 |
| | Hilbert-raster | **4.665** | 5.010 | **2.409** | 2.729 | 3.225 | 3.285 |
| | Hilbert-global | **4.658** | 4.996 | **2.400** | 2.714 | 3.241 | 3.286 |

(`change` and `pred` depend only on the traversal and are identical to Section 3.)

**Observations.**
1. **[A] The traversal ranking BSQ < Hilbert < BIP holds for Timestamp as well,** on every
   scene, in both rank H0 and C1. The traversal effect is not specific to MTF.
2. **[A] Where the traversal creates runs (BSQ, Hilbert), MTF beats Timestamp** in both
   rank H0 and C1 on every scene.
3. **[A/C] The difference is in how runs are paid for.** For BSQ the change rate is
   identical for both algorithms (it depends only on the traversal) and cost|nz is almost
   the same (scene 12: 2.344 vs. 2.361), yet Timestamp's C1 is higher. Since C1 =
   (fraction of nonzero ranks) × cost|nz, Timestamp produces more nonzero ranks than there
   are changes: on scene 12 BSQ, 31.3% of requests are changes, but 37.8% of Timestamp
   ranks are nonzero (for MTF both are 31.3%). Within a run
   of equal values, MTF gives rank 0 from the second element on (run lemma); Timestamp
   may not have moved the element to the head yet, so the second element can cost again.
   The run lemma holds for MTF, not for Timestamp.
4. **[A/C] Where there are almost no runs (BIP), Timestamp has the lower C1 on every
   scene** (e.g. 3.575 vs. 3.916 on scene 12). A plausible reading: MTF pulls every
   requested value to the head and pushes useful values back, while Timestamp moves more
   conservatively. In rank H0 the comparison on BIP is mixed (Timestamp slightly better on
   scenes 21 and 23, clearly worse on scene 12).
5. **[A] Metric sensitivity again:** on BIP, C1 and rank H0 disagree about which algorithm
   is better (scene 12). Both should be reported, with their meaning: C1 is the
   logarithmic access cost of the theory (Kamali & López-Ortiz 2014); rank H0 is closer
   to the size after entropy coding.

**[C] One-sentence summary.** The traversal decides how much locality there is; the
list-update algorithm decides how well it is used — MTF uses runs fully, Timestamp can
pay twice per run, so MTF wins whenever the traversal creates runs (on these data).

## 8. Review of Zhengwei's code (`default-workspace`, Nov 15)

Useful and verified: full-image Numba pipeline; 3D Hilbert (global) — identical to mine;
CAVE and Pavia results; Transpose encoder; dashboard; the observation that a per-band
entropy baseline is ≈ 3.5% better than the global one.

Issues to fix or state correctly before presenting:
1. **Timestamp.** The first version called `mtf_encode`; the updated version orders
   symbols by last-access time, which is MTF again (outputs are identical on every test).
   A Timestamp following the class definition is now in `src/timestamp.py` (Section 7);
   it can replace hers, or serve as the reference for checking her next version.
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

## 9. Next steps

Before the presentation (Nov 16, then code freeze):
- Reproduce one of Zhengwei's full-image rows (scene01) on this machine.
- Figures for slides: the directional-rate table (Section 4), one traversal comparison
  chart (Section 3), the 16 channel curves (Section 6), and MTF vs. Timestamp (Section 7).
- Tell Zhengwei about `src/timestamp.py`.

After the presentation:
- Real entropy coder (canonical Huffman or arithmetic) with headers; full roundtrip.
- Per-band entropy baseline.
- Traversal comparison on CAVE and Pavia at a common bit depth.
- Measure the second-order part (reuse-distance distribution) to explain the native
  bit-depth results.
- Optional: tile ordering that joins the exit of one tile to the entry of the next.
- Faster Timestamp (e.g. Numba) to run it at 16 bits and on full images.
- Verify the channel-index mapping of the spectral curves; Pavia band spacing.
