
"""Metrics for evaluating multispectral compression experiments.

The current implementation computes zero-order empirical Shannon entropy
from observed symbol frequencies. It does not model dependencies between
consecutive symbols or account for encoded file headers.
"""

import numpy as np


def empirical_entropy(sequence):
    """Compute zero-order empirical Shannon entropy in bits per symbol.

    The estimate uses the relative frequency of each distinct symbol.
    It is independent of symbol ordering and does not represent the
    exact size of an entropy-coded file.

    Args:
        sequence: One-dimensional sequence of discrete integer symbols.

    Returns:
        Empirical entropy in bits per symbol.
    """
    values = np.asarray(sequence)

    if values.size == 0:
        raise ValueError("Cannot compute entropy of an empty sequence")

    # Count occurrences and convert frequencies into probabilities.
    _, counts = np.unique(values, return_counts=True)
    probabilities = counts / values.size

    return float(
        -np.sum(probabilities * np.log2(probabilities))
    )
