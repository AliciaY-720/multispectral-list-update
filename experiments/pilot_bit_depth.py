
"""Compare bit depths for BIP and BSQ using MTF entropy."""

import argparse
from email.mime import image
import numpy as np

from src.list_update import mtf_encode_fast, mtf_decode_fast
from src.metrics import empirical_entropy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", help="Path to a multispectral .npy file")
    args = parser.parse_args()

    image = np.load(args.image)
    print("Full image range:", image.min(), image.max())
    print("Channel maxima:", image.max(axis=(0, 1)))
    assert image.ndim == 3 and image.shape[2] == 16
    assert image.dtype == np.uint16

    h, w, _ = image.shape
    crop = image[h // 2 - 16:h // 2 + 16,
                 w // 2 - 16:w // 2 + 16, :]

    print(f"Crop shape: {crop.shape}")
    print(f"Original range: {crop.min()} to {crop.max()}")
    print()
    print("Bits  Order  Unique   Raw H0   MTF H0   Gain")
    print("-" * 53)

    for bits in (16, 10, 8):
        # Define the ground truth at the selected bit depth.
        quantized = np.right_shift(crop, 16 - bits)
        alphabet_size = 1 << bits

        for order in ("BIP", "BSQ"):
            if order == "BIP":
                sequence = quantized.reshape(-1)
            else:
                sequence = quantized.transpose(2, 0, 1).reshape(-1)

            ranks = mtf_encode_fast(sequence, alphabet_size)

            # Lossless relative to the quantized ground truth.
            decoded = mtf_decode_fast(ranks, alphabet_size)
            assert np.array_equal(decoded, sequence)

            raw_h0 = empirical_entropy(sequence)
            mtf_h0 = empirical_entropy(ranks)
            gain = raw_h0 - mtf_h0

            print(
                f"{bits:>4}  {order:>5}  "
                f"{np.unique(sequence).size:>6}  "
                f"{raw_h0:>7.3f}  "
                f"{mtf_h0:>7.3f}  "
                f"{gain:>+7.3f}"
            )


if __name__ == "__main__":
    main()
