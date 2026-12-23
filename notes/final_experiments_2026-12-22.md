# Final experiments — notes (written 2026-12-22)

Experiments run: 2026-12-16 to 2026-12-18, on the machine described in the report.

## What was run
- `experiments/run_final.py`: 36 inputs x (16 list update configurations + 2 baselines) = 648 runs,
  all decoded and checked lossless. Results: `results/final.csv`.
- Inputs: 28 16-channel scenes (one view each) + a second view of scene 01, CAVE glass_tiles,
  Pavia University, UT-HSI-301 Forest / Suburban / Urban (251 bands), and two background-free
  crops (Forest-valid, Urban-valid).

## Differences from the earlier exploration (notes up to 2026-11-15)
- Actual arithmetic-coded sizes (header + frequency table + payload) instead of entropy estimates.
- Full 16-bit values only; no bit-depth reduction, byte splitting or channel reordering.
- Four algorithms (MTF, Timestamp, MTFE, Transpose) and four scans (BSQ, BSQ-vertical, BIP,
  global 3D Hilbert); Hilbert-raster dropped.
- Per-band baseline implemented (earlier listed as planned work).

## Where the numbers are
- `results/report_numbers.txt` (from `experiments/report_numbers.py`): every statistic in the report.
- `experiments/duplicate_spectra.py`: identical-spectra rates of Section 4.3.
- The report itself has the findings; they are not repeated here.