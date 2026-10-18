"""Quick comparison of BIP and BSQ traversal under fast MTF encoding.

This script is a small pilot that checks whether the ordering of a multispectral
crop changes the rank distribution produced by Move-to-Front encoding.  The same
crop is flattened with two traversal strategies and then compared by decoding
accuracy and compactness statistics.
"""

from pathlib import Path
import numpy as np

from src.linearization import bip_linearize, bsq_linearize
# from src.list_update import mtf_encode, mtf_decode
from src.list_update import mtf_encode_fast, mtf_decode_fast

# Load one representative scene to compare the two traversal orders on the same
# underlying image data.
data = np.load(Path("data/scene19_position06_view01_ms.npy"))

# Keep the pilot small and inspectable by focusing on one 32x32 crop.
crop = data[:32, :32, :]

initial_list = list(range(65536))

for name, linearize in [
    ("BIP", bip_linearize),
    ("BSQ", bsq_linearize),
]:
    # Flatten the crop in the chosen traversal order to obtain a 1D signal.
    sequence = linearize(crop).tolist()

    encoded = mtf_encode_fast(sequence, alphabet_size=65536)
    decoded = mtf_decode_fast(encoded, alphabet_size=65536)

    print(f"\n{name}")
    print("Requests:", len(sequence))
    print("MTF reconstruction:", decoded == sequence)
    print("First 20 MTF positions:", encoded[:20])
    print("Average MTF position:", np.mean(encoded))
    positions = np.asarray(encoded, dtype=np.int64)

    # The log-cost proxy is useful here because smaller MTF ranks tend to denote
    # more repeated, more locally structured data.
    log_cost = np.mean(np.log2(positions + 1))

    print("Average log2(position + 1):", log_cost)
    print("Position 0 frequency:", np.mean(positions == 0))
    print("Positions < 16 frequency:", np.mean(positions < 16))
    print("Positions < 256 frequency:", np.mean(positions < 256))