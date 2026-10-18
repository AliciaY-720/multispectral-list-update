
"""Benchmark BIP and BSQ traversals on nine fixed scene crops.

This experiment mirrors the earlier locality study but outputs a compact CSV so
multiple crop locations can be compared side by side.  The script intentionally
keeps the crop layout and output format stable while focusing on lossless MTF
reconstruction and rank compactness.
"""
import argparse
from pathlib import Path
import csv
import numpy as np

from src.linearization import bip_linearize, bsq_linearize
from src.list_update import mtf_encode_fast, mtf_decode_fast

# Quick pilot test: compare BIP vs. BSQ on the same nine fixed crops
# extracted from one multispectral scene.

# Select the input multispectral image from the command line.
parser = argparse.ArgumentParser(
    description="Evaluate BIP and BSQ MTF costs across nine fixed crops."
)

parser.add_argument(
    "image",
    type=Path,
    help="Path to the input multispectral .npy file.",
)

args = parser.parse_args()
npy_path = args.image

if not npy_path.is_file():
    raise FileNotFoundError(f"Input file not found: {npy_path}")

crop_size = 32
data = np.load(npy_path)
h, w, c = data.shape

# Use the same nine canonical locations as the earlier locality pilot.
# This keeps the comparison consistent across repeated experiments.
s = crop_size
row_positions = [0, h // 2 - s // 2, h - s]
col_positions = [0, w // 2 - s // 2, w - s]

crop_locations = [
    (f"{row_name}_{col_name}", r, col)
    for row_name, r in zip(["top", "mid", "bottom"], row_positions)
    for col_name, col in zip(["left", "center", "right"], col_positions)
]

results = []

# For each crop, flatten the data with each traversal method and measure
# whether the MTF encoding keeps the signal compact and lossless.
for crop_name, row, col in crop_locations:
    crop = data[row:row+s, col:col+s, :]

    for method_name, linearize in [
        ("BIP", bip_linearize),
        ("BSQ", bsq_linearize),
    ]:
        sequence = linearize(crop).tolist()

        encoded = mtf_encode_fast(
            sequence, alphabet_size=65536
        )
        decoded = mtf_decode_fast(
            encoded, alphabet_size=65536
        )

        positions = np.asarray(encoded, dtype=np.int64)

        result = {
            "scene": npy_path.stem,
            "crop": crop_name,
            "traversal": method_name,
            "requests": len(sequence),
            "unique_values": len(np.unique(sequence)),
            "avg_position": float(np.mean(positions)),
            "avg_log_cost": float(
                np.mean(np.log2(positions + 1))
            ),
            "position_lt_16": float(np.mean(positions < 16)),
            "position_lt_256": float(np.mean(positions < 256)),
            "exact_reconstruction": decoded == sequence,
        }

        results.append(result)

        print(
            f"{crop_name:15s} {method_name:3s} "
            f"log_cost={result['avg_log_cost']:.4f} "
            f"p<256={result['position_lt_256']:.2%} "
            f"exact={result['exact_reconstruction']}"
        )

# Save the per-crop summary so the pilot results can be compared later.
results_dir = Path("results")
results_dir.mkdir(exist_ok=True)

output_path = results_dir / f"{npy_path.stem}_mtf_9crops.csv"

with output_path.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

print(f"\nSaved: {output_path}")
