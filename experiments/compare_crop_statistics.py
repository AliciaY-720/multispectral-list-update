
"""Compare symbol recurrence in two multispectral image crops.

This experiment examines whether differences in exact-symbol repetition
help explain the observed MTF cost differences between two scenes.

The analysis uses fixed 32x32x16 center crops, with the same BIP and BSQ
linearizations and MTF initialization as the existing pilot experiments.
"""

import argparse
import numpy as np

from src.linearization import bip_linearize, bsq_linearize
from src.list_update import mtf_encode_fast
from src.representation import split_uint16


CROP_SIZE = 32


def center_crop(data, crop_size):
    """Extract the center crop using the existing pilot convention."""
    height, width, _ = data.shape

    row = height // 2 - crop_size // 2
    col = width // 2 - crop_size // 2

    return data[
        row:row + crop_size,
        col:col + crop_size,
        :
    ]


def adjacent_repeat_rate(sequence):
    """Measure the fraction of consecutive requests with equal symbols."""
    sequence = np.asarray(sequence)

    if sequence.size < 2:
        return 0.0

    return float(np.mean(sequence[1:] == sequence[:-1]))


def analyze_stream(data, linearize, alphabet_size):
    """Measure symbol diversity, exact repetition, and MTF rank locality.

    All MTF evaluations start from the fixed initial ordering
    [0, ..., alphabet_size - 1].
    """
    sequence = linearize(data)
    positions = np.asarray(
        mtf_encode_fast(sequence.tolist(), alphabet_size),
        dtype=np.int64,
    )

    return {
        "unique": int(np.unique(sequence).size),
        "adj_repeat": adjacent_repeat_rate(sequence),
        "rank0": float(np.mean(positions == 0)),
        "rank_lt16": float(np.mean(positions < 16)),
        "log_plus1": float(np.mean(np.log2(positions + 1))),
        "log_plus2": float(np.mean(np.log2(positions + 2))),
    }


def main():
    """Compare the same crop position across the selected scenes."""
    parser = argparse.ArgumentParser(
        description="Compare center-crop symbol and MTF statistics."
    )
    parser.add_argument(
        "images",
        nargs=2,
        help="Paths to two uint16 multispectral .npy images.",
    )
    args = parser.parse_args()

    for image_path in args.images:
        data = np.load(image_path)

        if data.dtype != np.uint16 or data.ndim != 3:
            raise ValueError("Expected a 3D uint16 array")

        if data.shape[2] != 16:
            raise ValueError("Expected 16 channels")

        crop = center_crop(data, CROP_SIZE)
        high, low = split_uint16(crop)

        print(f"\nScene: {image_path}", flush=True)

        for name, linearize in [
            ("BIP", bip_linearize),
            ("BSQ", bsq_linearize),
        ]:
            print(f"\n  {name}", flush=True)

            for rep_name, rep_data, alphabet_size in [
                ("uint16", crop, 65536),
                ("high", high, 256),
                ("low", low, 256),
            ]:
                stats = analyze_stream(
                    rep_data, linearize, alphabet_size
                )

                print(
                    f"    {rep_name:6s} "
                    f"unique={stats['unique']:5d} "
                    f"adj_repeat={stats['adj_repeat']:.2%} "
                    f"rank0={stats['rank0']:.2%} "
                    f"rank<16={stats['rank_lt16']:.2%} "
                    f"log+1={stats['log_plus1']:.4f} "
                    f"log+2={stats['log_plus2']:.4f}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
