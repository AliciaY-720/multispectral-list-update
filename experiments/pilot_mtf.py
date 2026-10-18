from pathlib import Path
import numpy as np

from src.linearization import bip_linearize, bsq_linearize
# from src.list_update import mtf_encode, mtf_decode
from src.list_update import mtf_encode_fast, mtf_decode_fast

data = np.load(Path("data/scene19_position06_view01_ms.npy"))

# Start with a small 32 × 32 × 16 crop
crop = data[:32, :32, :]

initial_list = list(range(65536))

for name, linearize in [
    ("BIP", bip_linearize),
    ("BSQ", bsq_linearize),
]:
    sequence = linearize(crop).tolist()

    encoded = mtf_encode_fast(sequence, alphabet_size=65536)
    decoded = mtf_decode_fast(encoded, alphabet_size=65536)

    print(f"\n{name}")
    print("Requests:", len(sequence))
    print("MTF reconstruction:", decoded == sequence)
    print("First 20 MTF positions:", encoded[:20])
    print("Average MTF position:", np.mean(encoded))
    positions = np.asarray(encoded, dtype=np.int64)

    log_cost = np.mean(np.log2(positions + 1))

    print("Average log2(position + 1):", log_cost)
    print("Position 0 frequency:", np.mean(positions == 0))
    print("Positions < 16 frequency:", np.mean(positions < 16))
    print("Positions < 256 frequency:", np.mean(positions < 256))