
"""Compare lossless multispectral compression baselines.

Evaluate direct uint16 MTF, independent raw-byte entropy, split-byte
MTF, and hybrid high-byte MTF using identical crops and traversals.

All reported costs are zero-order empirical entropy estimates in
bits per original uint16 sample, not actual compressed file sizes.
"""

import argparse
from pathlib import Path

import numpy as np

from src.list_update import mtf_encode_fast, mtf_decode_fast
from src.metrics import empirical_entropy


CROP_SIZE = 32


def center_crop(data):
    """Extract a spatial center crop while preserving all channels."""
    height, width, _ = data.shape
    row = (height - CROP_SIZE) // 2
    col = (width - CROP_SIZE) // 2
    return data[row:row + CROP_SIZE, col:col + CROP_SIZE, :]


def high_byte_agreement(crop):
    """Measure pairwise exact high-byte agreement between channels."""
    high = (crop >> 8).astype(np.uint8)
    channel_count = high.shape[2]
    scores = np.zeros((channel_count, channel_count), dtype=np.float64)

    for i in range(channel_count):
        for j in range(channel_count):
            scores[i, j] = np.mean(high[:, :, i] == high[:, :, j])

    return scores


def greedy_channel_order(scores):
    """Construct a deterministic channel permutation from high-byte agreement.

    Start at channel zero and repeatedly choose the remaining channel
    with the highest agreement to the current channel. Ties are resolved
    using the lowest channel index.
    """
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



def linearize(crop, traversal):
    """Convert a multispectral cube to BIP or BSQ sample ordering."""
    if traversal == "BIP":
        return crop.reshape(-1)
    if traversal == "BSQ":
        return crop.transpose(2, 0, 1).reshape(-1)
    raise ValueError(f"Unknown traversal: {traversal}")


def mtf_rank_entropy(sequence, alphabet_size):
    """Estimate zero-order entropy of MTF ranks and verify decoding."""
    encoded = mtf_encode_fast(
        sequence.tolist(),
        alphabet_size=alphabet_size,
    )
    decoded = mtf_decode_fast(
        encoded,
        alphabet_size=alphabet_size,
    )

    assert decoded == sequence.tolist(), "MTF decoding mismatch"
    return empirical_entropy(encoded)


def evaluate(crop, traversal):
    """Evaluate four models on the same losslessly represented samples."""
    samples = linearize(crop, traversal)

    high = (samples >> 8).astype(np.uint8)
    low = (samples & 255).astype(np.uint8)

    # Verify exact reconstruction of uint16 values from two byte streams.
    reconstructed = (
        (high.astype(np.uint16) << 8)
        | low.astype(np.uint16)
    )
    assert np.array_equal(samples, reconstructed)

    direct_mtf = mtf_rank_entropy(samples, 65536)

    # Zero-order source entropy without MTF transformation.
    direct_raw = empirical_entropy(samples)

    high_raw = empirical_entropy(high)
    low_raw = empirical_entropy(low)

    high_mtf = mtf_rank_entropy(high, 256)
    low_mtf = mtf_rank_entropy(low, 256)

    return {
        "Direct16-MTF": direct_mtf,
        "RawBytes": high_raw + low_raw,
        "SplitBytes-MTF": high_mtf + low_mtf,
        "Hybrid": high_mtf + low_raw,
        "Direct16-Raw": direct_raw,
    }


def main():
    """Print comparable entropy estimates for both traversal orders."""
    parser = argparse.ArgumentParser()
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

    crop = center_crop(data)
    
    # Learn a channel permutation from high-byte agreement in this crop.
    scores = high_byte_agreement(crop)
    order = greedy_channel_order(scores)
    reordered_crop = crop[:, :, order]

    # Verify that the inverse permutation restores the original channel order.
    assert np.array_equal(
        reordered_crop[:, :, np.argsort(order)],
        crop,
    )

    print(f"\nScene: {args.image.name}")
    print("Crop: center 32x32x16, original channel order")
    print("Units: estimated bits per original uint16 sample\n")


    experiments = [
        ("BIP original", crop, "BIP"),
        ("BIP high-agreement", reordered_crop, "BIP"),
        ("BSQ original", crop, "BSQ"),
    ]

    print(f"High-agreement channel order: {order.tolist()}\n")

    for name, experiment_crop, traversal in experiments:
        results = evaluate(experiment_crop, traversal)

        print(f"{name}:")
        for method, cost in results.items():
            print(f"  {method:16s} {cost:.4f}")

        winner = min(results, key=results.get)
        print(f"  Lowest estimate: {winner}\n")


        print(f"{traversal}:")
        for method, cost in results.items():
            print(f"  {method:16s} {cost:.4f}")

        winner = min(results, key=results.get)
        print(f"  Lowest estimate: {winner}\n")


if __name__ == "__main__":
    main()
