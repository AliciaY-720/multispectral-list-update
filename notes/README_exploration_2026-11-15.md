# Multispectral List-Update Compression

Course project for **EECS 6111 Advanced Algorithms**.

This project investigates how spatial–spectral traversal, symbol representation, and online list-update transformations affect the compressibility of 16-channel multispectral images. It compares **Move-to-Front (MTF)** and **TIMESTAMP** under four traversals: BIP, BSQ, and two variants of a 3D Hilbert traversal.

**Current status (November 15, 2026):** BIP/BSQ traversals; 3D Hilbert traversal (block-wise with raster tile order, and globally embedded); fast and reference MTF; TIMESTAMP following the class definition; reversible byte splitting; zero-order empirical entropy; directional exact-change rates; channel-ordering pilots; and traversal/algorithm comparisons are implemented. A complete entropy encoder and compressed-file format are **not yet implemented**. Reported entropy values are estimates, not measured compressed file sizes.

## Repository Structure

```text
multispectral-list-update/
├── assets/
│   └── spectral/                 # Channel response curves and light sources (versioned)
├── data/                         # Local .npy dataset files (Git ignored)
├── experiments/
│   ├── __init__.py
│   ├── pilot_linearization.py
│   ├── visualize_scene.py
│   ├── pilot_mtf.py
│   ├── pilot_mtf_9crops.py
│   ├── test_representation.py
│   ├── pilot_byte_mtf.py
│   ├── pilot_byte_mtf_9crops.py
│   ├── compare_crop_statistics.py
│   ├── test_entropy.py
│   ├── pilot_channel_order.py
│   ├── pilot_high_byte_order.py
│   ├── compare_baselines.py
│   ├── pilot_bit_depth.py
│   ├── pilot_max_model.py
│   └── compare_traversals.py     # BIP / BSQ / 3D Hilbert × MTF / TIMESTAMP
├── notes/
│   ├── preliminary_findings_2026-10-18.md
│   ├── gradient_guided_traversal_idea_2026-10-18.md
│   ├── experiment_findings_2026-11-01.md
│   └── experiment_findings_2026-11-15.md
├── figures/                      # Generated figures for slides and report (versioned)
├── results/                      # Local experiment outputs (Git ignored)
├── src/
│   ├── __init__.py
│   ├── linearization.py
│   ├── hilbert3d.py              # 3D Hilbert traversals + directional change rates
│   ├── list_update.py            # MTF (reference and Fenwick-tree)
│   ├── timestamp.py              # TIMESTAMP (class definition)
│   ├── representation.py
│   └── metrics.py
├── .gitignore
└── README.md
```

The diagram lists the scripts used in the current research workflow. Research notes are versioned alongside the code; large datasets and generated results remain local.

## Setup

The project uses Python, NumPy, and Matplotlib. From the repository root:

```bash
pip install numpy matplotlib
```

Run experiment modules from the **repository root** with `python -m ...` so that imports from `src` resolve correctly.

## Dataset

The main processed multispectral dataset (Tedla et al., ICCV 2025) is stored as NumPy arrays with shape **(1440, 2160, 16)** and dtype **`uint16`**. The 16 channels are combinations of **7 light sources** and the camera's **RGB responses**; their response curves are broad, overlapping, and irregularly spaced (curves in `assets/spectral/`; analysis in `notes/experiment_findings_2026-11-15.md`, Section 6). Channel index proximity should not be assumed to represent adjacent narrow spectral bands.

For cross-dataset comparison we also use **CAVE** (`glass_tiles`, 512 × 512 × 31) and **Pavia University** (610 × 340 × 103, values 0–8000).

Place `.npy` files in `data/`, for example:

```text
data/scene21_position13_view01_ms.npy
```

Do not commit the dataset or generated experiment outputs. Each collaborator must obtain the dataset separately.

### Ground truth and bit depth

- At 16 bits, the input arrays are the reference for lossless reconstruction: every decoded sample must match the original `uint16` value exactly.
- At reduced bit depth (10 or 8 bits), the **quantized image is the new ground truth**, and coding is lossless with respect to it, not to the original 16-bit data.
- Two 8-bit definitions are used: **shift** (`x >> 8`, used in the traversal experiments) and **global scaling** (`round(255 · x / max(x))`, one scale for all channels, used for cross-dataset statements because datasets differ in value range).

## Current Methods

### Traversal

For data arranged as `(H, W, C)`:

- **BIP (Band Interleaved by Pixel):** visit all channels for each pixel, then advance to the next pixel. Implemented using `data.reshape(-1)`.
- **BSQ (Band Sequential):** visit all spatial samples in one channel before moving to the next. Implemented using `data.transpose(2, 0, 1).reshape(-1)`.
- **Hilbert-raster:** cut the cube into 16 × 16 × 16 tiles, read each tile in 3D Hilbert order (Skilling 2004), and visit tiles in raster order. Requires `C = 16` and `H`, `W` divisible by 16.
- **Hilbert-global:** embed the whole box in one 2^b Hilbert cube and visit voxels in increasing Hilbert index, skipping padding. With `C = 16` this is also a sequence of complete 16³ Hilbert tiles, visited in Hilbert order instead of raster order.

Both Hilbert variants are exact bijections. `python -m src.hilbert3d` checks that every step changes exactly one coordinate by 1 (Morton/Z-order fails this check), that aligned sub-cubes are visited contiguously, and that linearization round-trips exactly.

### List-update algorithms

All encoders use an initial list ordered from `0` to `alphabet_size - 1` and emit **zero-based** ranks; each has an exact decoder.

- **MTF** (`src/list_update.py`): a reference encoder/decoder and a Fenwick-tree implementation.
- **TIMESTAMP** (`src/timestamp.py`): on the first request a symbol does not move; on a later request, it is inserted in front of the first item (from the head) that was requested at most once since its previous request; if there is none, it does not move. Hand check with list [A, B, C] and requests A, B, A, B: MTF ranks 0, 1, 1, 1; TIMESTAMP ranks 0, 1, 0, 1. `python -m src.timestamp` runs the hand cases and a randomized comparison against a literal transcription of the rule. TIMESTAMP scans the list up to the requested position, so it is only practical at 8–10 bits in pure Python.

### Symbol representations and coding models

- **Direct16-Raw:** zero-order entropy of the original `uint16` symbols, without MTF.
- **Direct16-MTF:** MTF on original `uint16` symbols (alphabet size 65,536), followed by rank-entropy estimation.
- **RawBytes:** reversibly split each `uint16` into high and low bytes, then evaluate their zero-order entropies independently, without MTF.
- **SplitBytes-MTF:** apply separate MTF transformations to the high- and low-byte streams (alphabet size 256 each).
- **Hybrid:** apply MTF to the high-byte stream, while evaluating the untransformed low-byte stream.

“Raw” means **without the list-update transform**, not uncompressed storage. The byte-stream models estimate the sum of the costs of both streams per original `uint16` sample. They do not exploit high/low cross-stream dependencies.

### Evaluation metrics

Let `r_i` be the zero-based rank of the `i`-th request.

$$
C_1 = \frac{1}{N}\sum_{i=1}^{N}\log_2(r_i+1)
\qquad
C_2 = \frac{1}{N}\sum_{i=1}^{N}\log_2(r_i+2)
$$

These are **logarithmic access-cost proxies**, not observed encoded bit rates or the classical full-cost list-update access model.

$$
H_0 = -\sum_x p(x)\log_2 p(x)
$$

**Zero-order empirical entropy** uses symbol frequencies without conditioning on prior symbols. For list-update methods it is measured on the **rank stream** (`rank_h0`); `raw_h0` is the entropy of the values themselves. Values exclude entropy-coder overhead, frequency tables, metadata, and channel permutations.

**Locality diagnostics** (`compare_traversals.py`):

- `p_y`, `p_x`, `p_c` — fraction of grid-adjacent pairs along each axis whose values differ. These depend only on the data.
- `change` — fraction of adjacent requests that differ. For MTF, rank 0 occurs exactly when a request repeats the previous one.
- `pred` — `a_y·p_y + a_x·p_x + a_c·p_c + a_jump·p_jump`, where `a_*` is the traversal's fraction of steps along each axis and `p_jump` is measured at the traversal's own non-unit steps. A first-order approximation of `change`, not an identity.
- `nonzero` — fraction of nonzero ranks. Equal to `change` for MTF; can be larger for TIMESTAMP, which may give a nonzero rank to a repeated value.
- `cost|nz` (`cost_given_nonzero`) — mean `log2(r + 1)` over nonzero ranks, so that `C1 = nonzero × cost|nz`. For MTF this is also the mean cost per change; for TIMESTAMP it is not.

## Reproducing the Current Experiments

All commands below run from the repository root.

### Self-tests

```bash
python -m src.hilbert3d
python -m src.timestamp
python -m experiments.test_representation
python -m experiments.test_entropy
```

### Traversal and algorithm comparison

```bash
python -m experiments.compare_traversals data/scene21_position13_view01_ms.npy data/scene12_position06_view01_ms.npy data/scene23_position06_view01_ms.npy
python -m experiments.compare_traversals data/scene21_position13_view01_ms.npy data/scene12_position06_view01_ms.npy data/scene23_position06_view01_ms.npy --depths 8 --algorithms MTF Timestamp --out results/compare_traversals_8bit_ts.csv
```

Nine `128 × 128 × 16` crops per scene; BIP, BSQ, Hilbert-raster and Hilbert-global; same initial list and no reset inside a crop; every rank stream is decoded and checked. Options: `--crop-size`, `--crops K` (first K of the nine crops), `--depths`, `--algorithms MTF Timestamp`, `--ts-max-bits` (default 10), `--no-verify`, `--out`.

### Earlier pilots

```bash
python -m experiments.pilot_linearization
python -m experiments.pilot_mtf
python -m experiments.pilot_mtf_9crops
python -m experiments.visualize_scene
python -m experiments.pilot_byte_mtf_9crops data/scene21_position13_view01_ms.npy
python -m experiments.compare_crop_statistics data/scene21_position13_view01_ms.npy data/scene23_position06_view01_ms.npy
python -m experiments.pilot_channel_order data/scene21_position13_view01_ms.npy
python -m experiments.pilot_high_byte_order data/scene23_position06_view01_ms.npy
python -m experiments.compare_baselines data/scene23_position06_view01_ms.npy
python -m experiments.pilot_bit_depth data/scene22_position06_view01_ms.npy
```

Some earlier pilots use an input path configured inside the script and evaluate `32 × 32 × 16` crops. `pilot_channel_order.py` and `pilot_high_byte_order.py` build greedy channel permutations from exact-value agreement (not Pearson correlation); `compare_baselines.py` evaluates the five coding models on the same center crop.

## Findings — November 15, 2026

Details and full tables: [`notes/experiment_findings_2026-11-15.md`](notes/experiment_findings_2026-11-15.md).

1. **Traversal ranking.** On 3 scenes × 9 crops of our dataset, at 16 and 8 bits, **BSQ < Hilbert < BIP** in change rate, `C1` and rank entropy, for both MTF and TIMESTAMP. The ranking follows each traversal's fraction of steps along the spectral axis (≈ 0, ≈ 1/3, 15/16).
2. **First-order directional model.** `pred`, computed from the data's directional exact-change rates, the traversal's step mix, and the change rate at its jumps, approximates the measured change rate closely: within 0.008 on scene averages; per crop, mean absolute error ≈ 0.0013, maximum ≈ 0.013.
3. **The two Hilbert layouts are close on average.** Scene averages of rank entropy differ by at most 0.03 bits (individual crops up to ≈ 0.14 bits at 16 bits). Because the variants differ in both tile order and in-tile orientation, this does not isolate the effect of tile order.
4. **Spectral exact equality explains the cross-dataset results.** At 8 bits (global scaling), `p_c` relative to `p_y`, `p_x` is much worse on our dataset (0.979 vs. ≈ 0.60), similar on CAVE (0.661 vs. ≈ 0.70), and much better on Pavia (0.597 vs. ≈ 0.89). In collaborator full-image results (native bit depth, not yet reproduced here), BSQ wins on our dataset and 3D Hilbert wins on CAVE and Pavia. Three datasets are evidence, not a theorem; at native bit depth the first-order differences are small and the second-order structure has not been measured yet.
5. **MTF vs. TIMESTAMP.** Where the traversal creates runs (BSQ, Hilbert), MTF has lower `C1` and rank entropy on every scene: MTF gives rank 0 from the second element of a run, while TIMESTAMP may pay again (scene 12, BSQ: 31.3% of requests are changes, but 37.8% of TIMESTAMP ranks are nonzero). Where runs are rare (BIP), TIMESTAMP has the lower `C1` on every scene; the rank-entropy comparison there is mixed.
6. **Baseline.** At 16 bits, MTF rank entropy exceeds raw entropy for BIP and both Hilbert variants; only BSQ is below it. A per-band entropy baseline has not been implemented yet and may be stronger than BSQ + MTF on our dataset.

## Preliminary Findings — October 18, 2026

The unified comparison covers **five scenes, one center crop per scene**. Each crop has `32 × 32 × 16 = 16,384` samples. The values below give the **lowest** estimated entropy among the five coding models for each traversal, in bits per original `uint16` sample (lower is better).

| Scene | BIP original | BIP high-agreement | BSQ original | Best BSQ model |
|:--|--:|--:|--:|:--|
| 03 | 12.3458 | 12.1711 | **11.0163** | SplitBytes-MTF |
| 13 | 8.0028 | 8.0028 | **6.3835** | SplitBytes-MTF |
| 14 | 13.3297 | 13.3297 | **13.1035** | SplitBytes-MTF |
| 21 | 7.3536 | 7.3536 | **6.8182** | Direct16-MTF |
| 23 | 12.9590 | 12.9590 | **12.1401** | Hybrid |

Observations at that time:

1. **Traversal matters.** In all five tested center crops, the best BSQ configuration has lower estimated rank/source entropy than the best BIP configuration, including high-agreement-reordered BIP.
2. **Representation matters.** The best BSQ method differs by scene. Neither byte splitting nor hybrid coding is uniformly optimal.
3. **Channel ordering can help, but gains vary.** Greedy high-byte agreement improves several BIP MTF estimates, while changing the overall lowest-cost BIP model only for Scene03 in this small comparison.
4. **The metric matters.** Logarithmic rank-cost improvements do not necessarily imply lower zero-order rank entropy.

These are **exploratory observations**. Per-crop channel permutations were calculated from the evaluation data, and their transmission overhead was not counted. See [`notes/preliminary_findings_2026-10-18.md`](notes/preliminary_findings_2026-10-18.md).

## Planned Work

- Add an actual lossless entropy encoder (canonical Huffman or arithmetic coding) and measure compressed bitstream size, including headers; validate the full round trip (entropy decode → inverse list update → inverse traversal).
- Add a per-band entropy baseline.
- Run the traversal comparison on CAVE and Pavia at a common bit depth.
- Measure the second-order structure (reuse-distance distribution) of each traversal.
- Faster TIMESTAMP (e.g. Numba) for 16-bit and full-image runs.
- Verify the channel-index mapping of the recovered spectral response curves.
- Measure runtime and memory.

## Notes for Collaborators

- Do **not** commit `data/`, dataset `.npy` files, or generated `results/` outputs.
- `assets/` holds small external inputs (e.g. calibration curves) and is versioned; small `.npy` files there are allowed by `.gitignore`.
- `figures/` holds generated figures used in slides and the report and is versioned; the script that produced each figure should be named in its caption or commit message.
- Run scripts from the repository root using `python -m experiments.<module>`.
- Treat results as preliminary until validated on larger data with an actual entropy-coding stage.
- Record methodological changes and findings in `notes/` instead of overwriting earlier dated research notes.
