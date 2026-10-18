
"""Validate lossless high-byte/low-byte representation of multispectral data.

This experiment uses a fixed 32x32x16 crop to verify that splitting uint16
samples into two uint8 arrays preserves their shape and exact values.
The test establishes correctness before evaluating MTF compression costs.
"""

from pathlib import Path
import numpy as np

from src.representation import split_uint16, merge_uint16


# Use the same scene and top-left crop as the initial MTF pilot.
data = np.load(
    Path("data/scene21_position13_view01_ms.npy")
)
crop = data[:32, :32, :]

# Apply the reversible representation transformation.
high, low = split_uint16(crop)
reconstructed = merge_uint16(high, low)

# Verify that reconstruction preserves every original uint16 sample.
exact = np.array_equal(crop, reconstructed)

print("Original dtype:", crop.dtype)
print("High dtype:", high.dtype)
print("Low dtype:", low.dtype)

print("Original shape:", crop.shape)
print("High shape:", high.shape)
print("Low shape:", low.shape)

print("Exact reconstruction:", exact)

# Inspect the resulting value ranges before running MTF experiments.
print("Original range:", int(crop.min()), int(crop.max()))
print("High range:", int(high.min()), int(high.max()))
print("Low range:", int(low.min()), int(low.max()))

# Fail explicitly if the lossless representation check does not pass.
assert exact, "High/low byte reconstruction failed"
