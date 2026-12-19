"""Decoders for the Timestamp and Transpose list-update encoders in mtf_core.py.

Both decoders keep the same list state as the encoders and invert them
symbol for symbol:

    timestamp_decode(timestamp_encode(seq, a), a) == seq
    transpose_decode(transpose_encode(seq, a), a) == seq

Timestamp uses the ordering property already used by timestamp_encode
(Schulz 1998): items requested at least twice come first, sorted by the time
of their second-most-recent request (l2), most recent first; items never
requested twice follow in their original order (by id). The decoder therefore
turns a rank into an order-statistic query on the same two Fenwick trees.
"""
import numpy as np
from numba import njit

from src.mtf_core import _bit_add, _bit_select


@njit(cache=True)
def timestamp_decode(ranks, alphabet):
    n = ranks.size
    bit_t = np.zeros(n + 3, dtype=np.int32)          # l2 values, index = l2 + 2
    bit_s = np.zeros(alphabet + 1, dtype=np.int32)   # l2 = -1 group, index = id + 1
    last = np.full(alphabet, -1, dtype=np.int32)
    l2 = np.full(alphabet, -1, dtype=np.int32)
    owner = np.full(n + 1, -1, dtype=np.int32)       # owner[t] = item whose l2 is t
    size_t = bit_t.size - 1
    size_s = bit_s.size - 1

    neg = alphabet
    for s in range(alphabet):
        _bit_add(bit_s, s + 1, 1)

    out = np.empty(n, dtype=np.uint16)
    for k in range(n):
        r = int(ranks[k])
        cnt = alphabet - neg                         # items with l2 >= 0
        if r < cnt:
            # position r in descending l2 order = (cnt - r)-th smallest l2
            p = _bit_select(bit_t, size_t, cnt - r)  # 0-based slot = l2 + 1
            s = owner[p - 1]
        else:
            p = _bit_select(bit_s, size_s, r - cnt + 1)
            s = p
        out[k] = s

        # identical state update to timestamp_encode
        q = l2[s]
        if q >= 0:
            _bit_add(bit_t, q + 2, -1)
            owner[q] = -1
        else:
            _bit_add(bit_s, s + 1, -1)
            neg -= 1
        prev = last[s]
        l2[s] = prev
        if prev >= 0:
            _bit_add(bit_t, prev + 2, 1)
            owner[prev] = s
        else:
            _bit_add(bit_s, s + 1, 1)
            neg += 1
        last[s] = k
    return out


@njit(cache=True)
def transpose_decode(ranks, alphabet):
    lst = np.arange(alphabet).astype(np.uint16)      # lst[position] = item
    out = np.empty(ranks.size, dtype=np.uint16)
    for k in range(ranks.size):
        p = int(ranks[k])
        s = lst[p]
        out[k] = s
        if p > 0:                                    # swap with predecessor
            lst[p] = lst[p - 1]
            lst[p - 1] = s
    return out


def inverse_order(seq, order, shape):
    """Undo a linearisation given its visiting order (e.g. 3D Hilbert):
    seq[i] is the value at flat index order[i] of the (H, W, C) cube."""
    flat = np.empty(seq.size, dtype=seq.dtype)
    flat[order] = seq
    return flat.reshape(shape)
