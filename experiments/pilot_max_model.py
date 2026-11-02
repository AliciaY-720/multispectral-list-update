
"""Measure empirical Max-Model locality for BIP and BSQ sequences."""

import argparse

import numpy as np


def max_distinct_in_windows(
    sequence: np.ndarray,
    window_size: int,
) -> int:
    """Return the maximum distinct-symbol count over all sliding windows.

    Assumes a one-dimensional sequence of nonnegative integer symbols.
    Maintains symbol frequencies to process all windows in linear time.
    """
    if not 1 <= window_size <= len(sequence):
        raise ValueError("Invalid window size.")

    values = sequence.astype(np.int64, copy=False)

    counts = np.bincount(
    values[:window_size],
    minlength=int(values.max()) + 1,
    )
    distinct = np.count_nonzero(counts)
    maximum = distinct
    total_distinct = int(distinct)

    for i in range(window_size, len(values)):
        outgoing = int(values[i - window_size])
        incoming = int(values[i])

        counts[outgoing] -= 1
        if counts[outgoing] == 0:
            distinct -= 1

        if counts[incoming] == 0:
            distinct += 1
        counts[incoming] += 1

        maximum = max(maximum, distinct)
        total_distinct += distinct

    num_windows = len(values) - window_size + 1
    average = total_distinct / num_windows
    return int(maximum), float(average)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", help="Path to multispectral .npy image")
    args = parser.parse_args()

    image = np.load(args.image)
    assert image.ndim == 3 and image.shape[2] == 16
    assert image.dtype == np.uint16

    height, width, _ = image.shape

    crop = image[
        height // 2 - 16:height // 2 + 16,
        width // 2 - 16:width // 2 + 16,
        :
    ]

    # Preserve the top 10 bits of the original 16-bit values.
    quantized = np.right_shift(crop, 6)

    # Only traversal order changes; symbols remain identical.
    sequences = {
        "BIP": quantized.reshape(-1),
        "BSQ": quantized.transpose(2, 0, 1).reshape(-1),
    }

    window_sizes = (16, 64, 256)

    print(f"Crop shape: {crop.shape}")
    print("Bit depth: 10")
    print(f"Total samples: {quantized.size}")
    print()
    print("Order  Unique   D(16)   D(64)   D(256)")
    print("-" * 44)

    for name, sequence in sequences.items():
        unique = np.unique(sequence).size

        results = [
            max_distinct_in_windows(sequence, w)
            for w in window_sizes
        ]

        print(f"\n{name} (Unique: {unique})")

        for window_size, (maximum, average) in zip(window_sizes, results):
            print(
                f"  w={window_size:>3}: "
                f"max={maximum:>3}, average={average:.2f}"
            )


if __name__ == "__main__":
    # Verify the sliding-window algorithm on a small example.
    toy = np.array([0, 0, 1, 0, 1, 2, 0, 1])
    assert max_distinct_in_windows(toy, 4)[0] == 3
    main()
