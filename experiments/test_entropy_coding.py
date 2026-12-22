"""Unit tests for src/entropy_coding.py (empty, constant, boundary, random and run-heavy
sequences over the full 16-bit alphabet). Run from the repository root:

    python -m unittest -v experiments.test_entropy_coding
"""
import unittest
import numpy as np
from src.entropy_coding import encode, decode, compressed_size


class EntropyCodingTests(unittest.TestCase):
    def roundtrip(self, seq):
        blob = encode(seq)
        actual = decode(blob)
        np.testing.assert_array_equal(actual, seq)
        self.assertEqual(actual.dtype, np.uint16)
        self.assertEqual(blob, encode(seq))
        s = compressed_size(blob)
        self.assertEqual(s['compressed_bytes'], len(blob))
        self.assertEqual(s['header_bytes'] + s['model_bytes'] + s['payload_bytes'], len(blob))
        return blob

    def test_empty_constant_and_boundaries(self):
        for seq in [[], [65535], [0]*10000, [65535]*10000, [0,65535]*1000,
                    [100,0,0,102,1,1]]:
            self.roundtrip(np.array(seq, dtype=np.uint16))

    def test_all_uint16_values(self):
        self.roundtrip(np.arange(65536, dtype=np.uint16))

    def test_random_and_sparse(self):
        rng = np.random.default_rng(6111)
        for n in (2, 10, 257, 10000, 100000):
            for alphabet in (2, 17, 256, 65536):
                self.roundtrip(rng.integers(0, alphabet, size=n, dtype=np.uint16))
        for _ in range(300):
            self.roundtrip(rng.integers(0, 65536, size=rng.integers(1, 1000), dtype=np.uint16))
        self.roundtrip(rng.choice(np.array([0, 9, 32768, 65535], dtype=np.uint16), 100000))

    def test_skew_and_runs(self):
        rng = np.random.default_rng(5)
        seq = np.zeros(1000000, dtype=np.uint16)
        seq[::100] = rng.integers(0, 65536, size=10000, dtype=np.uint16)
        blob = self.roundtrip(seq)
        self.assertLess(len(blob), seq.nbytes)
        self.roundtrip(np.repeat(np.arange(128, dtype=np.uint16), 800))

    def test_invalid_and_corruption(self):
        for bad in [np.array([-1]), np.array([65536]), np.array([1.2]), np.array([[1]])]:
            with self.assertRaises(ValueError):
                encode(bad)
        blob = encode(np.tile(np.array([0, 1, 2], dtype=np.uint16), 500))
        for bad in (blob[:5], b'FAIL'+blob[4:], blob[:20], blob[:-10]):
            with self.assertRaises(ValueError):
                decode(bad)
        bad = bytearray(blob)
        bad[-10] ^= 128
        with self.assertRaises(ValueError):
            decode(bad)


if __name__ == '__main__':
    unittest.main(verbosity=2)
