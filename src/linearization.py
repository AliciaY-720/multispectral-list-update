"""Traversal helpers for converting a multispectral scene into 1D sequences.

The central question in this project is whether a particular ordering of the
same underlying data makes local structure easier to exploit by later
compression or Move-to-Front coding.  BIP and BSQ are two intentionally simple
orderings used as baselines when evaluating locality and redundancy in the raw
multispectral tensor.
"""

import numpy as np


def bip_linearize(data: np.ndarray) -> np.ndarray:
    """Flatten in pixel-major order (BIP).

    For a cube shaped (H, W, C), this keeps the values for a single spatial
    location together before moving to the next pixel.  The resulting stream is
    useful as a baseline because it preserves local channel neighborhoods within
    each pixel while ignoring cross-pixel band structure.
    """
    return data.reshape(-1)


def bsq_linearize(data: np.ndarray) -> np.ndarray:
    """Flatten in band-major order (BSQ).

    The tensor is transposed to (C, H, W), so each channel occupies a compact
    block in memory before the final reshape.  This produces a sequence that is
    ordered by spectral band rather than by spatial location, which is useful
    for testing whether the signal is more compressible or predictable within a
    band than across neighboring pixels.
    """
    return data.transpose(2, 0, 1).reshape(-1)