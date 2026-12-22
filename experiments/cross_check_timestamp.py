"""cross_check_timestamp.py - compare two independently written Timestamp encoders.

src/mtf_core.py (Zhengwei Li): O(log n) kernel based on the ordering by the second most
recent request (Schulz 1998), used in all experiments.
src/timestamp.py (Beixuan Yang): direct list implementation of the class definition.

Both must give identical ranks on 300 random sequences (small alphabets, so that
first requests and repeats are frequent) and on one run-heavy sequence.
Run from the repository root:

    python -m experiments.cross_check_timestamp
"""
import numpy as np

from src import mtf_core as C
from src.timestamp import timestamp_encode as reference


def main():
    rng = np.random.default_rng(0)
    bad = 0
    for _ in range(300):
        a = int(rng.integers(2, 12))
        n = int(rng.integers(1, 60))
        s = rng.integers(0, a, n).astype(np.uint16)
        if not np.array_equal(np.asarray(C.timestamp_encode(s, a)), np.asarray(reference(s, a))):
            bad += 1
            if bad <= 3:
                print("mismatch:", a, s.tolist())
    print(f"random sequences: {bad} mismatches out of 300")

    s = np.repeat(rng.integers(0, 256, 3000), rng.integers(1, 6, 3000)).astype(np.uint16)
    fast = np.asarray(C.timestamp_encode(s, 256))
    ref = np.asarray(reference(s, 256))
    same = np.array_equal(fast, ref)
    print(f"run-heavy sequence ({s.size} symbols): identical {same}")
    ok = bad == 0 and same
    print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
