
"""Evaluate high-byte channel ordering and hybrid byte-stream coding.

Compare direct zero-order entropy and MTF rank entropy for the high
and low bytes of a uint16 multispectral crop.

All costs are estimates in bits per original uint16 sample.
They exclude headers, channel-permutation metadata, and coding overhead.
"""

import argparse
from pathlib import Path

import numpy as np

from src.list_update import mtf_encode_fast
from src.metrics import empirical_entropy


CROP_SIZE = 32
RANDOM_SEED = 42


def center_crop(data):
    """Extract a fixed-size spatial center crop."""
    height, width, _ = data.shape
    row = (height - CROP_SIZE) // 2
    col = (width - CROP_SIZE) // 2
    return data[row:row + CROP_SIZE, col:col + CROP_SIZE, :]


def high_byte_agreement(crop):
    """Measure exact high-byte agreement between pairs of channels."""
    high = (crop >> 8).astype(np.uint8)
    channel_count = high.shape[2]
    scores = np.zeros((channel_count, channel_count))

    for i in range(channel_count):
        for j in range(channel_count):
            scores[i, j] = np.mean(high[:, :, i] == high[:, :, j])

    return scores


def greedy_order(scores):
    """Build a deterministic nearest-neighbor channel ordering."""
    order = [0]
    remaining = set(range(1, scores.shape[0]))

    while remaining:
        current = order[-1]
        next_channel = max(
            sorted(remaining),
            key=lambda j: scores[current, j],
        )
        order.append(next_channel)
        remaining.remove(next_channel)

    return np.asarray(order, dtype=np.int64)


def mtf_entropy(sequence):
    """Compute zero-order entropy of MTF ranks for an 8-bit stream."""
    ranks = mtf_encode_fast(
        sequence.tolist(),
        alphabet_size=256,
    )
    return empirical_entropy(ranks)


def evaluate(crop, order):
    """Compare four coding models under one BIP channel ordering."""
    reordered = crop[:, :, order]

    # Verify that reversing the channel permutation restores the cube.
    assert np.array_equal(
        reordered[:, :, np.argsort(order)],
        crop,
    )

    high = (reordered >> 8).astype(np.uint8).reshape(-1)
    low = (reordered & 255).astype(np.uint8).reshape(-1)

    # Verify that byte splitting reconstructs the exact uint16 samples.
    restored = (
        (high.astype(np.uint16) << 8)
        | low.astype(np.uint16)
    ).reshape(reordered.shape)
    assert np.array_equal(restored, reordered)

    high_raw = empirical_entropy(high)
    low_raw = empirical_entropy(low)
    high_mtf = mtf_entropy(high)
    low_mtf = mtf_entropy(low)

    return {
        "high_raw": high_raw,
        "high_mtf": high_mtf,
        "low_raw": low_raw,
        "low_mtf": low_mtf,
        "raw_both": high_raw + low_raw,
        "mtf_both": high_mtf + low_mtf,
        "hybrid": high_mtf + low_raw,
        "reverse_hybrid": high_raw + low_mtf,
    }


def main():
    """Evaluate original, random, and high-byte agreement ordering."""
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    args = parser.parse_args()

    data = np.load(args.image)

    if data.ndim != 3 or data.dtype != np.uint16:
        raise ValueError("Expected a 3D uint16 array")
    if data.shape[2] != 16:
        raise ValueError("Expected 16 channels")

    crop = center_crop(data)
    similarity = high_byte_agreement(crop)

    orders = {
        "Original": np.arange(16),
        "Random": np.random.default_rng(
            RANDOM_SEED
        ).permutation(16),
        "High-agreement": greedy_order(similarity),
    }

    print(f"Scene: {args.image.name}")
    print("BIP, center 32x32x16")
    print("All entropy costs: estimated bits/original sample\n")

    for name, order in orders.items():
        result = evaluate(crop, order)

        print(f"{name}: {order.tolist()}")
        print(
            f"  High: raw={result['high_raw']:.4f}, "
            f"MTF={result['high_mtf']:.4f}"
        )
        print(
            f"  Low:  raw={result['low_raw']:.4f}, "
            f"MTF={result['low_mtf']:.4f}"
        )
        print(
            f"  Raw both={result['raw_both']:.4f}, "
            f"MTF both={result['mtf_both']:.4f}"
        )
        print(
            f"  Hybrid={result['hybrid']:.4f}, "
            f"Reverse hybrid={result['reverse_hybrid']:.4f}"
        )
        print()


if __name__ == "__main__":
    main()
