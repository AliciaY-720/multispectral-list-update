
"""Evaluate the effect of channel ordering on BIP and MTF performance.

This pilot compares original, random, and similarity-based channel
permutations on a fixed 32x32x16 multispectral crop.

Channel similarity is measured by exact-value agreement across spatial
pixels. The greedy ordering is a heuristic and is not guaranteed to
minimize MTF cost or entropy.

All permutations are lossless and all MTF evaluations use the same
initial symbol ordering.
"""

import argparse
from pathlib import Path

import numpy as np

from src.linearization import bip_linearize
from src.list_update import mtf_encode_fast, mtf_decode_fast
from src.metrics import empirical_entropy


CROP_SIZE = 32
RANDOM_SEED = 42


def center_crop(data, crop_size):
    """Extract the center crop using the existing pilot convention."""
    height, width, _ = data.shape

    row = height // 2 - crop_size // 2
    col = width // 2 - crop_size // 2

    return data[row:row + crop_size, col:col + crop_size, :]


def channel_agreement(crop):
    """Compute pairwise exact-value agreement between spectral channels.

    Agreement[i, j] is the fraction of spatial pixels where channels
    i and j contain identical uint16 sample values.
    """
    channels = crop.shape[2]
    agreement = np.zeros((channels, channels), dtype=np.float64)

    for i in range(channels):
        for j in range(channels):
            agreement[i, j] = np.mean(
                crop[:, :, i] == crop[:, :, j]
            )

    return agreement


def greedy_channel_order(agreement):
    """Construct a channel path using pairwise exact-value agreement.

    Start from channel 0 and repeatedly select the unused channel with
    the highest agreement to the most recently selected channel.
    Ties are resolved by the smallest channel index.

    This heuristic considers adjacent channels only and does not
    optimize the complete MTF request sequence.
    """
    channels = agreement.shape[0]

    order = [0]
    remaining = set(range(1, channels))

    while remaining:
        current = order[-1]

        next_channel = max(
            sorted(remaining),
            key=lambda j: agreement[current, j]
        )

        order.append(next_channel)
        remaining.remove(next_channel)

    return np.asarray(order, dtype=np.int64)


def evaluate_order(crop, order):
    """Measure BIP MTF costs after applying a channel permutation."""
    reordered = crop[:, :, order]

    # A channel permutation must preserve the original cube exactly
    # when its inverse permutation is applied.
    inverse_order = np.argsort(order)
    assert np.array_equal(reordered[:, :, inverse_order], crop)

    sequence = bip_linearize(reordered).tolist()

    encoded = mtf_encode_fast(sequence, alphabet_size=65536)
    decoded = mtf_decode_fast(encoded, alphabet_size=65536)

    assert decoded == sequence, "MTF reconstruction failed"

    ranks = np.asarray(encoded, dtype=np.int64)

    return {
        "log_plus1": float(np.mean(np.log2(ranks + 1))),
        "log_plus2": float(np.mean(np.log2(ranks + 2))),
        "entropy": empirical_entropy(ranks),
        "rank_lt16": float(np.mean(ranks < 16)),
    }


def main():
    """Compare three channel orders under identical BIP conditions."""
    parser = argparse.ArgumentParser(
        description="Test BIP channel permutation sensitivity."
    )
    parser.add_argument(
        "image",
        type=Path,
        help="Path to a multispectral uint16 .npy file.",
    )
    args = parser.parse_args()

    data = np.load(args.image)

    if data.ndim != 3 or data.dtype != np.uint16:
        raise ValueError("Expected a 3D uint16 array")

    if data.shape[2] != 16:
        raise ValueError("Expected 16 channels")

    crop = center_crop(data, CROP_SIZE)
    agreement = channel_agreement(crop)

    original_order = np.arange(16)
    random_order = np.random.default_rng(
        RANDOM_SEED
    ).permutation(16)
    similarity_order = greedy_channel_order(agreement)

    orders = [
        ("Original", original_order),
        ("Random", random_order),
        ("Similarity", similarity_order),
    ]

    print(f"Scene: {args.image.name}")
    print(f"Crop: center {CROP_SIZE}x{CROP_SIZE}x16\n")

    for name, order in orders:
        metrics = evaluate_order(crop, order)

        print(f"{name:10s} order={order.tolist()}")
        print(
            f"  log+1={metrics['log_plus1']:.4f} "
            f"log+2={metrics['log_plus2']:.4f} "
            f"entropy={metrics['entropy']:.4f} "
            f"p<16={metrics['rank_lt16']:.2%}"
        )


if __name__ == "__main__":
    main()
