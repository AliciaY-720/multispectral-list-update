
"""Compare MTF rank costs for direct uint16 and split-byte representations.

This pilot uses a fixed multispectral crop and evaluates BIP and BSQ
traversals under three symbol representations: original uint16 values,
high bytes, and low bytes.

Each MTF stream starts with the natural symbol order [0, ..., m-1].
The reported logarithmic cost is an experimental proxy, not an actual
compressed bitrate.
"""

from pathlib import Path
import numpy as np

from src.linearization import bip_linearize, bsq_linearize
from src.list_update import mtf_encode_fast, mtf_decode_fast
from src.representation import split_uint16, merge_uint16


data = np.load(Path("data/scene21_position13_view01_ms.npy"))
crop = data[:32, :32, :]

high, low = split_uint16(crop)

# Verify that the representation itself is reversible before encoding.
assert np.array_equal(merge_uint16(high, low), crop)

traversals = [
    ("BIP", bip_linearize),
    ("BSQ", bsq_linearize),
]

representations = [
    ("uint16", crop, 65536),
    ("high", high, 256),
    ("low", low, 256),
]

results = {}

for traversal_name, linearize in traversals:
    print(f"\n{traversal_name}")

    for rep_name, rep_data, alphabet_size in representations:
        sequence = linearize(rep_data).tolist()

        # Encode each representation independently with its own alphabet.
        encoded = mtf_encode_fast(sequence, alphabet_size)
        decoded = mtf_decode_fast(encoded, alphabet_size)

        assert decoded == sequence, (
            f"MTF reconstruction failed: {traversal_name}/{rep_name}"
        )

        positions = np.asarray(encoded, dtype=np.int64)

        # Normalize the rank-based proxy by the number of source samples.
        # High and low byte costs will be summed for their combined result.
        avg_log_cost = float(np.mean(np.log2(positions + 1)))

        results[(traversal_name, rep_name)] = avg_log_cost

        print(
            f"  {rep_name:6s} "
            f"avg_log_cost={avg_log_cost:.4f} "
            f"p<16={np.mean(positions < 16):.2%} "
            f"exact=True"
        )

    direct = results[(traversal_name, "uint16")]
    split = (
        results[(traversal_name, "high")]
        + results[(traversal_name, "low")]
    )

    # Each source sample contributes one high-byte and one low-byte symbol.
    # Summing their per-symbol means gives the proxy per source sample.
    print(f"  Direct uint16 proxy/sample: {direct:.4f}")
    print(f"  Split bytes proxy/sample:   {split:.4f}")
    print(f"  Difference (split-direct): {split - direct:+.4f}")
