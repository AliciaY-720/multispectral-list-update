"""Measure local repeat structure across fixed scene crops.

This script checks whether different linearization orders preserve the original
crop and whether nearby values repeat frequently enough to suggest a good
candidate ordering for later compression or MTF analysis.
"""

from pathlib import Path
import numpy as np

from src.linearization import bip_linearize, bsq_linearize


CROP_SIZE = 32
WINDOWS = [16, 64, 256, 1024]


def recent_repeat_rate(sequence, window):
    """Fraction of values whose same symbol appeared recently in the stream."""
    last_seen = {}
    repeats = 0

    for i, value in enumerate(sequence):
        value = int(value)

        if value in last_seen and i - last_seen[value] <= window:
            repeats += 1

        last_seen[value] = i

    return repeats / len(sequence)


def get_crop_positions(height, width, crop_size):
    """Return the nine fixed crop locations used for the scene analysis."""
    half = crop_size // 2

    return {
        "top_left": (
            0,
            0,
        ),
        "top_center": (
            0,
            width // 2 - half,
        ),
        "top_right": (
            0,
            width - crop_size,
        ),
        "mid_left": (
            height // 2 - half,
            0,
        ),
        "center": (
            height // 2 - half,
            width // 2 - half,
        ),
        "mid_right": (
            height // 2 - half,
            width - crop_size,
        ),
        "bottom_left": (
            height - crop_size,
            0,
        ),
        "bottom_center": (
            height - crop_size,
            width // 2 - half,
        ),
        "bottom_right": (
            height - crop_size,
            width - crop_size,
        ),
    }


def analyze_crop(crop, name, row_start, col_start):
    """Print crop-level reconstruction and repeat statistics for one region."""
    bip = bip_linearize(crop)
    bsq = bsq_linearize(crop)

    # Reconstruction checks ensure that each flattening is only a reordering of
    # the original data, not a lossy transformation.
    bip_reconstructed = bip.reshape(crop.shape)

    bsq_reconstructed = (
        bsq.reshape(
            crop.shape[2],
            crop.shape[0],
            crop.shape[1]
        )
        .transpose(1, 2, 0)
    )

    bip_exact = np.array_equal(crop, bip_reconstructed)
    bsq_exact = np.array_equal(crop, bsq_reconstructed)

    # Basic statistics highlight whether the crop is locally repetitive or highly
    # variable, which is a useful signal for later entropy/MTF comparisons.
    unique_values = len(np.unique(crop))

    bip_adjacent = np.mean(bip[1:] == bip[:-1])
    bsq_adjacent = np.mean(bsq[1:] == bsq[:-1])

    print("\n" + "=" * 70)
    print(f"Crop: {name}")
    print(
        f"Rows: {row_start} to {row_start + crop.shape[0] - 1}"
    )
    print(
        f"Cols: {col_start} to {col_start + crop.shape[1] - 1}"
    )

    print("Crop shape:", crop.shape)
    print("Unique values:", unique_values)

    print("BIP exact reconstruction:", bip_exact)
    print("BSQ exact reconstruction:", bsq_exact)

    print(
        "BIP adjacent exact repeats:",
        bip_adjacent
    )

    print(
        "BSQ adjacent exact repeats:",
        bsq_adjacent
    )

    for window in WINDOWS:
        bip_rate = recent_repeat_rate(bip, window)
        bsq_rate = recent_repeat_rate(bsq, window)

        print(
            f"BIP repeat within {window}:",
            bip_rate
        )

        print(
            f"BSQ repeat within {window}:",
            bsq_rate
        )


def main():
    """Analyze all nine fixed crop positions for a single multispectral scene."""
    npy_path = Path(
        "data/scene19_position06_view01_ms.npy"
    )

    data = np.load(npy_path)

    print("File:", npy_path.name)
    print("Full shape:", data.shape)
    print("Dtype:", data.dtype)
    print("Min:", data.min())
    print("Max:", data.max())

    if data.ndim != 3:
        raise ValueError(
            f"Expected a 3D array, got shape {data.shape}"
        )

    h, w, c = data.shape

    positions = get_crop_positions(
        h,
        w,
        CROP_SIZE
    )

    for name, (row_start, col_start) in positions.items():
        crop = data[
            row_start:row_start + CROP_SIZE,
            col_start:col_start + CROP_SIZE,
            :
        ]

        analyze_crop(
            crop,
            name,
            row_start,
            col_start
        )


if __name__ == "__main__":
    main()