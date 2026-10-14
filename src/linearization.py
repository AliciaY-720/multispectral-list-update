# src/linearization.py

import numpy as np


def bip_linearize(data: np.ndarray) -> np.ndarray:
    # H x W x C -> pixel by pixel, all channels at each pixel
    return data.reshape(-1)


def bsq_linearize(data: np.ndarray) -> np.ndarray:
    # H x W x C -> C x H x W -> one whole band at a time
    return data.transpose(2, 0, 1).reshape(-1)