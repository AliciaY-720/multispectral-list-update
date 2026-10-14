from pathlib import Path
import numpy as np

from src.linearization import bip_linearize, bsq_linearize


npy_path = Path("data/scene08_position01_view01_ms.npy")
data = np.load(npy_path)

h, w, _ = data.shape

row_start = h // 2 - 16
col_start = w // 2 - 16

crop = data[
    row_start:row_start + 32,
    col_start:col_start + 32,
    :
]

bip = bip_linearize(crop)
bsq = bsq_linearize(crop)

print("Crop shape:", crop.shape)
print("BIP length:", len(bip))
print("BSQ length:", len(bsq))

print("\nBIP first 32:")
print(bip[:32])
print("\nCrop [0, 0, :]:")
print(crop[0, 0, :])
print("\nCrop [0, 1, :]:")
print(crop[0, 1, :])
print("\nBSQ first 32:")
print(bsq[:32])


bip_reconstructed = bip.reshape(crop.shape)

bsq_reconstructed = (
    bsq.reshape(16, crop.shape[0], crop.shape[1])
       .transpose(1, 2, 0)
)

print(
    "BIP exact reconstruction:",
    np.array_equal(crop, bip_reconstructed)
)

print(
    "BSQ exact reconstruction:",
    np.array_equal(crop, bsq_reconstructed)
)

print(
    "BIP adjacent exact repeats:",
    np.mean(bip[1:] == bip[:-1])
)

print(
    "BSQ adjacent exact repeats:",
    np.mean(bsq[1:] == bsq[:-1])
)

print(
    "Unique values:",
    len(np.unique(bip))
)

def recent_repeat_rate(sequence, window):
    last_seen = {}
    repeats = 0

    for i, value in enumerate(sequence):
        value = int(value)

        if value in last_seen and i - last_seen[value] <= window:
            repeats += 1

        last_seen[value] = i

    return repeats / len(sequence)


for window in [16, 64, 256, 1024]:
    print(
        f"BIP repeat within {window}:",
        recent_repeat_rate(bip, window)
    )
    print(
        f"BSQ repeat within {window}:",
        recent_repeat_rate(bsq, window)
    )