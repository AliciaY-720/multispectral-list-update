
"""Reversible representations for multispectral image samples.

This module provides lossless transformations between uint16 samples and
separate high-byte and low-byte arrays. The transformation preserves every
original sample value and can be inverted without additional metadata.
"""

import numpy as np


def split_uint16(data: np.ndarray):
    """Split a uint16 array into high and low uint8 arrays.

    The high byte contains bits 8-15, while the low byte contains bits 0-7.
    Both outputs preserve the shape of the input array.

    Args:
        data: Multispectral data stored as uint16.

    Returns:
        A pair (high, low) of uint8 arrays.

    Raises:
        ValueError: If the input dtype is not uint16.
    """
    if data.dtype != np.uint16:
        raise ValueError("Expected uint16 input")

    # Extract the upper and lower eight bits independently.
    high = (data >> 8).astype(np.uint8)
    low = (data & 0xFF).astype(np.uint8)

    return high, low


def merge_uint16(high: np.ndarray, low: np.ndarray):
    """Reconstruct the original uint16 array from its two byte arrays.

    Each sample is reconstructed as (high << 8) | low. This is the exact
    inverse of split_uint16 when both inputs are unchanged.

    Args:
        high: Array containing the upper eight bits of each sample.
        low: Array containing the lower eight bits of each sample.

    Returns:
        The reconstructed uint16 array.

    Raises:
        ValueError: If the arrays have different shapes or invalid dtypes.
    """
    if high.shape != low.shape:
        raise ValueError("High and low byte shapes must match")

    if high.dtype != np.uint8 or low.dtype != np.uint8:
        raise ValueError("Expected uint8 inputs")

    # Promote before shifting to preserve all 16 bits.
    return (
        (high.astype(np.uint16) << 8)
        | low.astype(np.uint16)
    )
