"""Static zero-order arithmetic coding for one-dimensional uint16 streams.

Wire format (little endian): magic (4 bytes), n (uint64), k (uint32),
CRC32 of the original uint16 stream (uint32), k sorted (uint16 symbol,
uint32 count) records, then the MSB-first arithmetic payload.

The stream carries its own frequency model. Shape, traversal, list-update
algorithm and alphabet initialisation are outer-container metadata.
The reference implementation uses exact counts, with n <= 2**29.
"""
import struct
import zlib
import numpy as np
from numba import njit

_MAGIC = b"AC01"
_HEADER = struct.Struct("<4sQII")
_ENTRY = np.dtype([("symbol", "<u2"), ("count", "<u4")])
_MAX_N = 1 << 29
_ALPHABET = 65536
_TOP = (1 << 32) - 1
_HALF = 1 << 31
_QUARTER = 1 << 30
_THREE_QUARTERS = 3 << 30


@njit(inline="always")
def _put_bit(out, pos, bit):
    if pos // 8 >= out.size:
        raise ValueError("arithmetic output buffer overflow")
    if bit:
        out[pos // 8] |= 1 << (7 - pos % 8)
    return pos + 1


@njit(inline="always")
def _get_bit(data, pos):
    # Arithmetic decoding uses zero extension after the final encoded bit.
    if pos // 8 >= data.size:
        return 0
    return (data[pos // 8] >> (7 - pos % 8)) & 1


@njit(cache=True)
def _encode(seq, cum):
    n = len(seq)
    # For exact counts with total <= 2**29, 32-bit arithmetic precision
    # adds <1 bit/symbol; the uint16 order-0 entropy is <=16 bits/symbol.
    out = np.zeros(2*n + (n+7)//8 + 16, dtype=np.uint8)
    total = cum[-1]
    lo, hi = 0, _TOP
    pending, pos = 0, 0
    for s in seq:
        width = hi - lo + 1
        hi = lo + (width * cum[int(s)+1]) // total - 1
        lo = lo + (width * cum[int(s)]) // total
        while True:
            if hi < _HALF:
                bit = 0
            elif lo >= _HALF:
                bit = 1
                lo -= _HALF
                hi -= _HALF
            elif lo >= _QUARTER and hi < _THREE_QUARTERS:
                pending += 1
                lo -= _QUARTER
                hi -= _QUARTER
                lo *= 2
                hi = hi * 2 + 1
                continue
            else:
                break
            pos = _put_bit(out, pos, bit)
            for _ in range(pending):
                pos = _put_bit(out, pos, 1-bit)
            pending = 0
            lo *= 2
            hi = hi * 2 + 1
    pending += 1
    bit = 0 if lo < _QUARTER else 1
    pos = _put_bit(out, pos, bit)
    for _ in range(pending):
        pos = _put_bit(out, pos, 1-bit)
    return out[:(pos+7)//8]


@njit(cache=True)
def _decode(payload, symbols, cum, n):
    total = cum[-1]
    out = np.empty(n, dtype=np.uint16)
    lo, hi, code, pos = 0, _TOP, 0, 0
    for _ in range(32):
        code = code * 2 + _get_bit(payload, pos)
        pos += 1
    for i in range(n):
        width = hi - lo + 1
        value = ((code - lo + 1) * total - 1) // width
        # Binary search on cumulative counts of active symbols only.
        left, right = 0, len(symbols)
        while left + 1 < right:
            mid = (left + right) // 2
            if cum[mid] <= value:
                left = mid
            else:
                right = mid
        out[i] = symbols[left]
        hi = lo + (width * cum[left+1]) // total - 1
        lo = lo + (width * cum[left]) // total
        while True:
            if hi < _HALF:
                pass
            elif lo >= _HALF:
                lo -= _HALF
                hi -= _HALF
                code -= _HALF
            elif lo >= _QUARTER and hi < _THREE_QUARTERS:
                lo -= _QUARTER
                hi -= _QUARTER
                code -= _QUARTER
            else:
                break
            lo *= 2
            hi = hi * 2 + 1
            code = code * 2 + _get_bit(payload, pos)
            pos += 1
    return out


def _checksum(seq):
    return zlib.crc32(np.ascontiguousarray(seq, dtype="<u2"))


def encode(sequence):
    """Return a self-contained bytes object (model + payload + checksum)."""
    seq = np.asarray(sequence)
    if seq.ndim != 1 or seq.dtype.kind not in "iu":
        raise ValueError("expected a one-dimensional integer array")
    n = seq.size
    if n > _MAX_N:
        raise ValueError("stream exceeds 2**29 symbols; split into blocks")
    if n and (int(seq.min()) < 0 or int(seq.max()) >= _ALPHABET):
        raise ValueError("symbols must be between 0 and 65535")
    seq = np.ascontiguousarray(seq, dtype=np.uint16)
    counts = np.bincount(seq, minlength=_ALPHABET).astype(np.int64)
    symbols = np.flatnonzero(counts)
    k = len(symbols)
    entries = np.empty(k, dtype=_ENTRY)
    entries["symbol"] = symbols
    entries["count"] = counts[symbols]
    if k <= 1:
        payload = b""  # model alone reconstructs the entire stream
    else:
        cum = np.empty(_ALPHABET + 1, dtype=np.int64)
        cum[0] = 0
        np.cumsum(counts, out=cum[1:])
        payload = _encode(seq, cum).tobytes()
    return _HEADER.pack(_MAGIC, n, k, _checksum(seq)) + entries.tobytes() + payload


def decode(blob):
    """Recover the exact uint16 stream; no original data/model is needed."""
    blob = memoryview(blob)
    if len(blob) < _HEADER.size:
        raise ValueError("truncated header")
    magic, n, k, checksum = _HEADER.unpack_from(blob)
    if magic != _MAGIC or n > _MAX_N or k > min(n, _ALPHABET):
        raise ValueError("invalid arithmetic stream header")
    offset = _HEADER.size + k * _ENTRY.itemsize
    if len(blob) < offset:
        raise ValueError("truncated frequency table")
    entries = np.frombuffer(blob, dtype=_ENTRY, count=k, offset=_HEADER.size)
    symbols = np.asarray(entries["symbol"], dtype=np.uint16)
    counts = np.asarray(entries["count"], dtype=np.int64)
    if (np.any(counts <= 0) or int(counts.sum()) != n
            or np.any(symbols[1:] <= symbols[:-1])):
        raise ValueError("invalid frequency table")
    payload = np.frombuffer(blob[offset:], dtype=np.uint8)
    if k <= 1:
        if payload.size:
            raise ValueError("unexpected payload for empty/constant stream")
        out = np.full(n, symbols[0] if k else 0, dtype=np.uint16)
    else:
        if not payload.size:
            raise ValueError("missing arithmetic payload")
        cum = np.empty(k+1, dtype=np.int64)
        cum[0] = 0
        np.cumsum(counts, out=cum[1:])
        out = _decode(payload, symbols, cum, n)
    if _checksum(out) != checksum:
        raise ValueError("decoded stream checksum mismatch")
    return out


def compressed_size(blob):
    """Break down actual encoded bytes (not an entropy estimate)."""
    magic, n, k, _ = _HEADER.unpack_from(blob)
    if magic != _MAGIC:
        raise ValueError("invalid magic")
    model = k * _ENTRY.itemsize
    return {"header_bytes": _HEADER.size, "model_bytes": model,
            "payload_bytes": len(blob) - _HEADER.size - model,
            "compressed_bytes": len(blob), "n_symbols": n}
