# Multispectral List-Update Compression

Course project for **EECS 6111 Advanced Algorithms**.

This project investigates how spatial–spectral traversal, symbol representation, and online list-update transformations affect the compressibility of 16-channel multispectral images. The current implementation focuses on **Move-to-Front (MTF)**; **TIMESTAMP** and a 3D locality-preserving traversal are planned.

**Current status (October 18, 2026):** BIP/BSQ traversal, fast and reference MTF implementations, reversible byte splitting, zero-order empirical entropy, channel-ordering pilots, and unified compression-baseline comparisons are implemented. A complete entropy encoder and compressed-file format are **not yet implemented**. Reported entropy values are estimates, not measured compressed file sizes.

## Repository Structure

```text
multispectral-list-update/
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
│   └── compare_baselines.py
├── notes/
│   └── preliminary_findings_2026-10-18.md
├── results/                      # Local experiment outputs (Git ignored)
├── src/
│   ├── __init__.py
│   ├── linearization.py
│   ├── list_update.py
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

The current processed multispectral dataset is stored as NumPy arrays with shape **(1440, 2160, 16)** and dtype **`uint16`**. The 16 channels are derived from different illumination conditions and RGB camera responses; channel index proximity should not be assumed to represent adjacent narrow spectral bands.

The input arrays are the reference for lossless reconstruction: every decoded sample must match the original processed `uint16` value exactly.

Place `.npy` files in `data/`, for example:

```text
data/scene21_position13_view01_ms.npy
```

Do not commit the dataset or generated experiment outputs. Each collaborator must obtain the dataset separately.

## Current Methods

### Traversal

For data arranged as `(H, W, C)`:

- **BIP (Band Interleaved by Pixel):** visit all channels for each pixel, then advance to the next pixel. Implemented using `data.reshape(-1)`.
- **BSQ (Band Sequential):** visit all spatial samples in one channel before moving to the next. Implemented using `data.transpose(2, 0, 1).reshape(-1)`.
- **3D locality-preserving traversal:** planned; not yet implemented.

### List-update transformation

`src/list_update.py` contains a reference MTF encoder/decoder and a faster Fenwick-tree-based implementation. MTF uses an initial list ordered from `0` to `alphabet_size - 1`; emitted ranks are **zero-based**. The encoders/decoders have passed exact round-trip tests on synthetic sequences and multispectral crops.

**TIMESTAMP has not yet been implemented.** The current experiments do not constitute a comparison between online list-update algorithms.

### Symbol representations and coding models

- **Direct16-Raw:** zero-order entropy of the original `uint16` symbols, without MTF.
- **Direct16-MTF:** MTF on original `uint16` symbols (alphabet size 65,536), followed by rank-entropy estimation.
- **RawBytes:** reversibly split each `uint16` into high and low bytes, then evaluate their zero-order entropies independently, without MTF.
- **SplitBytes-MTF:** apply separate MTF transformations to the high- and low-byte streams (alphabet size 256 each).
- **Hybrid:** apply MTF to the high-byte stream, while evaluating the untransformed low-byte stream.

“Raw” means **without the MTF transform**, not uncompressed storage. The byte-stream models estimate the sum of the costs of both streams per original `uint16` sample. They do not exploit high/low cross-stream dependencies.

### Evaluation metrics

The initial pilots report rank statistics and two diagnostic logarithmic costs:

$$
C_1 = \frac{1}{N}\sum_{i=1}^{N}\log_2(r_i+1)
$$

$$
C_2 = \frac{1}{N}\sum_{i=1}^{N}\log_2(r_i+2)
$$

Here, `r_i` is the zero-based MTF rank. These are **cost proxies**, not observed encoded bit rates or the classical full-cost list-update access model.

The baseline comparisons use **zero-order empirical Shannon entropy**:

$$
H_0 = -\sum_x p(x)\log_2 p(x)
$$

This quantity uses symbol frequencies without conditioning on prior symbols. For MTF methods, entropy is measured on the **MTF rank stream**. The reported unit is **estimated bits per original `uint16` sample**; values exclude entropy-coder overhead, frequency tables, metadata, and channel permutations.

## Reproducing the Current Experiments

All commands below run from the repository root.

### Preliminary traversal and MTF tests

```bash
python -m experiments.pilot_linearization
python -m experiments.pilot_mtf
python -m experiments.pilot_mtf_9crops
python -m experiments.visualize_scene
```

These earlier pilots may use an input path configured inside each script. The MTF pilots check exact reconstruction and evaluate one or nine `32 × 32 × 16` crops; the nine-crop experiment writes a local CSV in `results/`.

### Representation and byte-splitting pilots

```bash
python -m experiments.test_representation
python -m experiments.pilot_byte_mtf_9crops data/scene21_position13_view01_ms.npy
python -m experiments.test_entropy
```

`test_representation.py` verifies reversible high/low-byte splitting. `test_entropy.py` checks known entropy values. `pilot_byte_mtf_9crops.py` compares direct and split-byte MTF across nine crops and two traversals, including logarithmic-cost and entropy measurements; it writes a CSV under `results/`.

### Symbol statistics and channel ordering

```bash
python -m experiments.compare_crop_statistics data/scene21_position13_view01_ms.npy data/scene23_position06_view01_ms.npy
python -m experiments.pilot_channel_order data/scene21_position13_view01_ms.npy
python -m experiments.pilot_high_byte_order data/scene23_position06_view01_ms.npy
```

`pilot_channel_order.py` compares original, fixed-seed random, and greedy direct-`uint16` exact-agreement permutations. `pilot_high_byte_order.py` uses **high-byte exact-value agreement** to construct a greedy channel permutation and compares raw, MTF, and hybrid byte-stream entropy estimates.

The high-byte agreement score between channels `i` and `j` is the fraction of crop pixels whose high-byte values match exactly. The greedy heuristic starts with channel 0 and repeatedly selects the highest-agreement unused channel. This is **not** Pearson correlation or an optimization of the complete MTF cost.

### Unified compression-baseline comparison

```bash
python -m experiments.compare_baselines data/scene03_position06_view01_ms.npy
python -m experiments.compare_baselines data/scene13_position06_view01_ms.npy
python -m experiments.compare_baselines data/scene14_position06_view01_ms.npy
python -m experiments.compare_baselines data/scene21_position13_view01_ms.npy
python -m experiments.compare_baselines data/scene23_position06_view01_ms.npy
```

`compare_baselines.py` evaluates the five coding models under **BIP original**, **BIP high-byte-agreement reordered**, and **BSQ original** on the same `32 × 32 × 16` center crop, with exact byte reconstruction and MTF round-trip checks. The best reported method is selected by its zero-order entropy estimate, not by measured file size.

## Preliminary Findings — October 18, 2026

The unified comparison covers **five scenes, one center crop per scene**. Each crop has `32 × 32 × 16 = 16,384` samples. The values below give the **lowest** estimated entropy among the five coding models for each traversal, in bits per original `uint16` sample (lower is better).

| Scene | BIP original | BIP high-agreement | BSQ original | Best BSQ model |
|:--|--:|--:|--:|:--|
| 03 | 12.3458 | 12.1711 | **11.0163** | SplitBytes-MTF |
| 13 | 8.0028 | 8.0028 | **6.3835** | SplitBytes-MTF |
| 14 | 13.3297 | 13.3297 | **13.1035** | SplitBytes-MTF |
| 21 | 7.3536 | 7.3536 | **6.8182** | Direct16-MTF |
| 23 | 12.9590 | 12.9590 | **12.1401** | Hybrid |

Current observations:

1. **Traversal matters.** In all five tested center crops, the best BSQ configuration has lower estimated rank/source entropy than the best BIP configuration, including high-agreement-reordered BIP.
2. **Representation matters.** The best BSQ method differs by scene. Neither byte splitting nor hybrid coding is uniformly optimal.
3. **Channel ordering can help, but gains vary.** Greedy high-byte agreement improves several BIP MTF estimates, while changing the overall lowest-cost BIP model only for Scene03 in this small comparison.
4. **The metric matters.** Logarithmic rank-cost improvements do not necessarily imply lower zero-order rank entropy. For Scene21, the nine-crop byte-splitting experiment showed increased entropy in all 18 BIP/BSQ crop configurations, despite some improvements in logarithmic-cost proxies.

These are **exploratory observations**, not conclusions about actual full-image compressed size. Per-crop channel permutations were calculated from the evaluation data, and their transmission overhead was not counted. The best configuration is selected after examining the alternatives, so this table does not represent a single predetermined encoder applied unchanged to unseen scenes.

See [`notes/preliminary_findings_2026-10-18.md`](notes/preliminary_findings_2026-10-18.md) for the longer experimental record, interpretations, and open questions.

## Planned Work

- Implement and evaluate **TIMESTAMP** alongside MTF using a consistent list-update cost definition.
- Confirm the course project's emphasis on list-update access cost versus compression performance.
- Add an actual lossless entropy encoder and measure compressed bitstream size, including necessary overhead.
- Test additional crops, scenes, and larger or full-image sequences.
- Evaluate fixed channel permutations on held-out regions/scenes and account for permutation metadata.
- Investigate a 3D locality-preserving traversal.
- Measure runtime and memory; validate end-to-end exact reconstruction.

## Notes for Collaborators

- Do **not** commit `data/`, `.npy` files, or generated `results/` outputs.
- Run scripts from the repository root using `python -m experiments.<module>`.
- Treat results as preliminary until validated on larger data with an actual entropy-coding stage.
- Record methodological changes and findings in `notes/` instead of overwriting earlier dated research notes.
