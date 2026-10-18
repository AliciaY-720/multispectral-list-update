# Multispectral List-Update Compression

Course project for **EECS 6111 Advanced Algorithms**.

This project studies how different spatial-spectral linearization strategies affect locality and list-update compression for 16-channel multispectral images.

Current work focuses on comparing:

- **BSQ** (Band Sequential)
- **BIP** (Band Interleaved by Pixel)
- A locality-preserving **3D traversal** to be added later

The list-update algorithms planned for evaluation include:

- **Move-to-Front (MTF)** — implemented and tested
- **Timestamp** — planned

The current pilot experiments use the published 16-channel multispectral dataset and analyze exact-symbol recurrence and MTF rank distributions. The full compression pipeline, including entropy coding, is not yet implemented.

---

## Repository Structure

```text
multispectral-list-update/
├── data/
│   └── *.npy
├── experiments/
│   ├── __init__.py
│   ├── pilot_linearization.py
│   ├── pilot_mtf.py
│   ├── pilot_mtf_9crops.py
│   └── visualize_scene.py
├── results/
│   └── .gitkeep
├── src/
│   ├── __init__.py
│   ├── linearization.py
│   ├── list_update.py
│   └── metrics.py
├── .gitignore
└── README.md
```

### Main files

#### `src/linearization.py`

Contains the current BSQ and BIP linearization functions.

#### `src/list_update.py`

Contains reference and Fenwick-tree-based fast MTF encoders/decoders. The fast implementation uses the fixed initial symbol ordering `0, 1, ..., alphabet_size - 1`. Exact round-trip reconstruction has been verified for synthetic sequences and real multispectral crops.

#### `experiments/pilot_linearization.py`

Runs pilot experiments on fixed `32 × 32 × 16` crops from a multispectral image.

For each crop, it currently reports:

- number of unique values
- exact reconstruction check
- adjacent exact-symbol repeat rate
- repeat-within-window rates for windows 16, 64, 256, and 1024

These repeat-within-window measurements are currently used only as preliminary locality diagnostics. They are not the final MTF/Timestamp evaluation metrics.

#### `experiments/pilot_mtf.py`

Evaluates fast MTF on a single `32 × 32 × 16` crop with BIP and BSQ traversal. Reports exact reconstruction, average MTF position, mean `log2(position + 1)`, and rank frequencies.

#### `experiments/pilot_mtf_9crops.py`

Compares fast MTF on nine fixed crops using BIP and BSQ and saves crop-level results to a CSV in `results/`. Each crop/traversal starts from the same fresh initial MTF list.

#### `experiments/visualize_scene.py`

Creates visualizations of a multispectral scene, including:

- grayscale previews of the 16 channels
- mean-channel visualization
- pseudo-RGB preview
- visualization of the 9 pilot crop locations

---

## Python Setup

The project currently uses Python with NumPy and Matplotlib.

Install the required packages with:

```bash
pip install numpy matplotlib
```

A virtual environment is optional for now.

---

## Dataset

The multispectral files are NumPy arrays with shape:

```text
(H, W, 16)
```

For the current published dataset:

```text
H = 1440
W = 2160
C = 16
dtype = uint16
```

Example file:

```text
scene01_position01_view01_ms.npy
```

Place `.npy` files inside:

```text
data/
```

The `data/` folder and `.npy` files are ignored by Git and are not included in the repository.

Each collaborator therefore needs to download or copy the dataset separately.

---

## How to Run

Run all commands from the repository root directory.

For example:

```bash
cd multispectral-list-update
```

---

## Run the Pilot Linearization Experiment

From the repository root, run:

```bash
python -m experiments.pilot_linearization
```

The script currently evaluates fixed `32 × 32 × 16` crops using both BIP and BSQ.

To test a different `.npy` file, open:

```text
experiments/pilot_linearization.py
```

and change the input path, for example:

```python
npy_path = Path("data/scene01_position01_view01_ms.npy")
```

Then run again:

```bash
python -m experiments.pilot_linearization
```

---

## Run the MTF Pilot Experiments

From the repository root, run the single-crop experiment:

```bash
python -m experiments.pilot_mtf
```

Or run the nine-crop comparison:

```bash
python -m experiments.pilot_mtf_9crops
```

Both scripts currently use `scene19_position06_view01_ms.npy`; edit `npy_path` inside the corresponding script to select another file. The nine-crop script writes a scene-specific CSV under `results/`, which is ignored by Git.

MTF ranks and their logarithmic cost are diagnostic measures, **not actual compressed bit rates**. Both scripts verify exact MTF decoding.

---

## Visualize a Multispectral Scene

### 1. Put the `.npy` file in the `data/` folder

For example:

```text
data/scene01_position01_view01_ms.npy
```

### 2. Open

```text
experiments/visualize_scene.py
```

### 3. Change the input path

For example:

```python
npy_path = Path("data/scene01_position01_view01_ms.npy")
```

### 4. Run from the repository root

```bash
python -m experiments.visualize_scene
```

### 5. Check the generated figures

Generated images are saved in:

```text
results/
```

The current visualization includes a pseudo-RGB preview using channels approximately corresponding to:

```text
(14, 7, 2)
```

This is only a convenient visualization and is **not a true RGB reconstruction**.

The visualization script can also show the 9 fixed pilot crop locations used by `pilot_linearization.py`.

---

## Current Linearizations

### BIP — Band Interleaved by Pixel

For data with shape:

```text
H × W × C
```

BIP visits all 16 channels of one spatial pixel before moving to the next pixel.

Conceptually:

```text
pixel(0,0): c0, c1, ..., c15
pixel(0,1): c0, c1, ..., c15
...
```

Current implementation:

```python
data.reshape(-1)
```

---

### BSQ — Band Sequential

BSQ visits the complete spatial image of one channel before moving to the next channel.

Conceptually:

```text
channel 0: all spatial pixels
channel 1: all spatial pixels
...
channel 15: all spatial pixels
```

Current implementation:

```python
data.transpose(2, 0, 1).reshape(-1)
```

---

## Current Pilot Setup

Each image is sampled using 9 fixed crop locations:

```text
top_left
top_center
top_right
mid_left
mid_center
mid_right
bottom_left
bottom_center
bottom_right
```

Each crop has size:

```text
32 × 32 × 16
```

so each linearized sequence contains:

```text
32 × 32 × 16 = 16,384 requests
```

These small crops are currently used for pilot analysis, debugging, and validating the sequence construction.

They are **not intended to be the final evaluation size**. For the current nine-crop MTF experiment, each crop/traversal is encoded independently with a fresh initial list.

---

## Current Symbol Representation

The published multispectral data are stored as:

```text
uint16
```

At the moment, each `uint16` sample value is treated directly as one list item.

This gives a possible symbol universe of:

```text
0 ... 65535
```

We are also considering reversible alternative representations, especially splitting each 16-bit value into:

```text
high byte + low byte
```

This remains lossless because the original `uint16` value can be reconstructed exactly from the two bytes.

The high byte may have stronger locality, while the low byte may behave more like noise. This remains a hypothesis to test.

This is currently an experimental extension and is not yet part of the main pipeline.

---

## Current MTF Pilot Results and Limitations

The project now includes a reference MTF implementation and a faster Fenwick-tree-based encoder/decoder. The fast implementation returns 0-based MTF positions and has passed exact reconstruction checks on synthetic sequences and real multispectral crops.

Current pilot metrics include average rank, mean `log2(position + 1)`, and the fraction of ranks below selected thresholds. The logarithmic metric is a **cost proxy**, not a measured encoding bit rate.

For `scene19_position06_view01_ms.npy`, BSQ had a lower mean `log2(position + 1)` than BIP in all nine tested `32 × 32 × 16` crops. All 18 BIP/BSQ MTF round trips reconstructed exactly.

These observations are limited to this scene, crop size, initial-list setup, and direct `uint16` representation. Without an entropy-coding stage, we cannot yet claim that BSQ produces smaller compressed files.

---

## Current Research Direction

The main goal is to study how spatial-spectral ordering affects list-update behavior.

The current comparison is centered on:

```text
BSQ
BIP
3D locality-preserving traversal
```

followed by:

```text
MTF
Timestamp
```

The project now evaluates actual MTF positions in addition to repeat-within-window measurements. Further work will add Timestamp, alternative traversals and representations, entropy coding, and actual compressed-size evaluation.

---

## Planned Next Steps

- Implement Timestamp
- Extend MTF rank and access-cost evaluation to more scenes
- Add a 3D locality-preserving traversal
- Compare traversal strategies across multiple scenes
- Compare direct `uint16` results with reversible high-byte / low-byte splitting
- Explore alternative bit-depth representations, distinguishing lossy changes from reversible ones
- Evaluate larger crops and possibly full-image sequences where practical
- Add a fixed entropy-coding stage
- Compare final compressed size and bit rate
- Measure runtime and memory usage
- Verify exact reconstruction of the full compression/decompression pipeline

---

## Notes for Collaborators

Please do **not** commit:

```text
data/
*.npy
results/*
```

The `.gitignore` file already excludes these files.

Before running the project:

1. Clone the repository.
2. Put the required `.npy` files inside `data/`.
3. Install NumPy and Matplotlib.
4. Run scripts from the repository root using `python -m ...`.

Example pilot command:

```bash
python -m experiments.pilot_linearization
```

Example MTF commands:

```bash
python -m experiments.pilot_mtf
python -m experiments.pilot_mtf_9crops
```

Example visualization command:

```bash
python -m experiments.visualize_scene
```

If a script cannot find the `src` package, make sure you are running the command from the repository root rather than from inside the `experiments/` folder.
