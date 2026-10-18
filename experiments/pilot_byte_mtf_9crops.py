
"""Evaluate reversible byte splitting across nine multispectral crops.

This experiment compares direct uint16 and split-byte representations under
BIP and BSQ traversals. Each representation is independently MTF-encoded
using a fixed initial symbol ordering.

The combined high/low byte cost is normalized per original uint16 sample.
All reported logarithmic costs are experimental proxies, not actual bitrates.

The input image is selected from the command line.
"""

from src.metrics import empirical_entropy
import argparse
from pathlib import Path
import csv
import numpy as np

from src.linearization import bip_linearize, bsq_linearize
from src.list_update import mtf_encode_fast, mtf_decode_fast
from src.representation import split_uint16, merge_uint16


# Change this path when evaluating a different image.
CROP_SIZE = 32

def parse_args():
    """Parse the input image path from the command line."""
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate direct uint16 and split-byte MTF costs "
            "on nine fixed multispectral crops."
        )
    )

    parser.add_argument(
        "image",
        type=Path,
        help="Path to the input multispectral .npy file.",
    )

    return parser.parse_args()


def get_crop_locations(height, width, crop_size):
    """Return nine fixed crop origins distributed across the image."""
    if crop_size > min(height, width):
        raise ValueError("Crop size exceeds image dimensions")

    rows = [
        0,
        height // 2 - crop_size // 2,
        height - crop_size,
    ]
    cols = [
        0,
        width // 2 - crop_size // 2,
        width - crop_size,
    ]

    return [
        (f"{row_name}_{col_name}", row, col)
        for row_name, row in zip(
            ["top", "mid", "bottom"], rows
        )
        for col_name, col in zip(
            ["left", "center", "right"], cols
        )
    ]


def evaluate_mtf(data, linearize, alphabet_size):
    """Compute MTF rank statistics and verify exact decoding.

    A new initial list [0, ..., alphabet_size-1] is used for each
    evaluation, making the crop and representation comparisons consistent.
    """
    sequence = linearize(data).tolist()

    encoded = mtf_encode_fast(sequence, alphabet_size)
    decoded = mtf_decode_fast(encoded, alphabet_size)

    # Verify that MTF preserves the complete symbol sequence.
    if decoded != sequence:
        raise AssertionError("MTF reconstruction failed")

    positions = np.asarray(encoded, dtype=np.int64)

    # Compare two logarithmic cost proxies.
    # log2(rank + 1) assigns zero cost to rank 0.
    # log2(rank + 2) assigns at least one unit of cost to every request.
    # Neither metric represents an actual entropy-coded bitrate.
    return {
        "avg_log_cost": float(np.mean(np.log2(positions + 1))),
        "avg_log_cost_plus2": float(np.mean(np.log2(positions + 2))),
        "avg_position": float(np.mean(positions)),
        "p_lt_16": float(np.mean(positions < 16)),
        "p_lt_256": float(np.mean(positions < 256)),
        # Estimate the zero-order entropy of the MTF rank distribution.
        # This measures symbol-frequency uncertainty, not actual encoded file size.
        "entropy": empirical_entropy(positions),
    }


def main():
    """Compare both traversals and representations for all nine crops."""
    args = parse_args()
    npy_path = args.image

    if not npy_path.is_file():
        raise FileNotFoundError(f"Input file not found: {npy_path}")

    data = np.load(npy_path)

    if data.dtype != np.uint16 or data.ndim != 3:
        raise ValueError("Expected a 3D uint16 multispectral array")

    height, width, channels = data.shape
    if channels != 16:
        raise ValueError("Expected 16 spectral channels")

    results = []

    traversals = [
        ("BIP", bip_linearize),
        ("BSQ", bsq_linearize),
    ]

    for crop_name, row, col in get_crop_locations(
        height, width, CROP_SIZE
    ):
        crop = data[
            row:row + CROP_SIZE,
            col:col + CROP_SIZE,
            :
        ]

        high, low = split_uint16(crop)

        # Splitting must preserve every original sample exactly.
        assert np.array_equal(merge_uint16(high, low), crop)

        for traversal_name, linearize in traversals:
            direct = evaluate_mtf(crop, linearize, 65536)
            high_result = evaluate_mtf(high, linearize, 256)
            low_result = evaluate_mtf(low, linearize, 256)

            # Each original sample produces one high-byte and one
            # low-byte symbol. Their mean costs therefore add.
            direct_cost = direct["avg_log_cost"]
            high_cost = high_result["avg_log_cost"]
            low_cost = low_result["avg_log_cost"]
            split_cost = high_cost + low_cost

            # Each source sample generates one direct MTF rank or two byte ranks.
            # Summing the byte-stream entropies gives an estimate per uint16 sample.
            direct_entropy = direct["entropy"]
            high_entropy = high_result["entropy"]
            low_entropy = low_result["entropy"]
            split_entropy = high_entropy + low_entropy

            entropy_reduction_pct = 100 * (
                direct_entropy - split_entropy
            ) / direct_entropy

            # Alternative proxy: each MTF request has a minimum cost of one.
            direct_cost_plus2 = direct["avg_log_cost_plus2"]
            split_cost_plus2 = (
                high_result["avg_log_cost_plus2"]
                + low_result["avg_log_cost_plus2"]
            )

            reduction_plus2_pct = 100 * (
                direct_cost_plus2 - split_cost_plus2
            ) / direct_cost_plus2

            difference = split_cost - direct_cost
            reduction_pct = 100 * (
                direct_cost - split_cost
            ) / direct_cost

            results.append({
                "scene": npy_path.stem,
                "crop": crop_name,
                "traversal": traversal_name,
                "requests": crop.size,
                "direct_log_cost": direct_cost,
                "high_log_cost": high_cost,
                "low_log_cost": low_cost,
                "split_log_cost": split_cost,
                "difference": difference,
                "reduction_pct": reduction_pct,
                "high_p_lt_16": high_result["p_lt_16"],
                "low_p_lt_16": low_result["p_lt_16"],
                "exact_reconstruction": True,
                "direct_log_cost_plus2": direct_cost_plus2,
                "split_log_cost_plus2": split_cost_plus2,
                "reduction_plus2_pct": reduction_plus2_pct,
                "direct_entropy": direct_entropy,
                "high_entropy": high_entropy,
                "low_entropy": low_entropy,
                "split_entropy": split_entropy,
                "entropy_reduction_pct": entropy_reduction_pct,
            })

            print(
                f"{crop_name:15s} {traversal_name:3s} "
                f"log+1={reduction_pct:+.2f}% "
                f"log+2={reduction_plus2_pct:+.2f}% "
                f"entropy={entropy_reduction_pct:+.2f}% "
                f"exact=True",
                flush=True,
            )

    # Save one CSV per scene without overwriting previous scene results.
    output_dir = Path("results")
    output_dir.mkdir(exist_ok=True)

    output_path = (
        output_dir / f"{npy_path.stem}_byte_mtf_9crops.csv"
    )

    with output_path.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=results[0].keys()
        )
        writer.writeheader()
        writer.writerows(results)

    print(f"\nSaved: {output_path}")


if __name__ == "__main__":
    main()
