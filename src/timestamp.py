"""
Timestamp list-update algorithm (Albers 1998), as defined in class.

Research note
-------------
Rule. On a request to x (at position p in the list):
  * If x has never been requested before, x does not move.
  * Otherwise, let t_x be the time of x's previous request. Scan the items in
    front of x from the head. Insert x immediately in front of the FIRST item y
    that was requested AT MOST ONCE (0 or 1 times) in the interval (t_x, now).
    If no such y exists, x does not move.

Why this is not MTF. MTF always moves x to the head. Timestamp moves x past an
item y only if y has been "cold" since x was last used. A list ordered purely
by last-access time is exactly MTF, so an implementation that stores only
last-access times cannot be Timestamp.

Constant-time test for "y requested at most once since t_x":
  keep, for every symbol, its last request time `last` and the time of the
  request before that, `prev`. Then
      y was requested at most once in (t_x, now)   <=>   prev[y] < t_x
  (two or more requests after t_x would make prev[y] > t_x).

Cost. Each access scans at most p items, so the worst case is O(p) per access.
Fine for an 8-bit alphabet (p < 256); too slow in pure Python for 16-bit data.

Conventions (shared by encoder and decoder, same as src.list_update):
  initial list [0, 1, ..., alphabet-1]; "never requested" means no move;
  rank = 0-based position of x before the update.

Hand check (list [A, B, C] = [0, 1, 2], requests A, B, A, B):
  MTF ranks 0, 1, 1, 1;  Timestamp ranks 0, 1, 0, 1.
Self-test: python -m src.timestamp
"""


from __future__ import annotations

import numpy as np

NEVER = -(1 << 62)          # time stamp meaning "no such request"


def _update(lst: list[int], pos: list[int], last, prev, x: int, p: int, now: int) -> None:
    """Apply the Timestamp move for symbol x at position p, then record time `now`."""
    t_x = last[x]
    if t_x != NEVER:                               # first request: no move
        for i in range(p):                         # scan from the head
            y = lst[i]
            if prev[y] < t_x:                      # y requested <= 1 times since t_x
                lst.insert(i, lst.pop(p))          # move x in front of y
                for j in range(i, p + 1):          # positions i..p shifted by one
                    pos[lst[j]] = j
                break
    prev[x] = last[x]
    last[x] = now


def timestamp_encode(seq, alphabet: int) -> np.ndarray:
    """Timestamp ranks (0-based list positions) for a sequence of ints in [0, alphabet)."""
    lst = list(range(alphabet))
    pos = list(range(alphabet))
    last = np.full(alphabet, NEVER, dtype=np.int64)
    prev = np.full(alphabet, NEVER, dtype=np.int64)
    out = np.empty(len(seq), dtype=np.int64)
    for now, x in enumerate(seq):
        x = int(x)
        p = pos[x]
        out[now] = p
        _update(lst, pos, last, prev, x, p, now)
    return out


def timestamp_decode(ranks, alphabet: int) -> np.ndarray:
    """Exact inverse: the decoder replays the same list updates."""
    lst = list(range(alphabet))
    pos = list(range(alphabet))
    last = np.full(alphabet, NEVER, dtype=np.int64)
    prev = np.full(alphabet, NEVER, dtype=np.int64)
    out = np.empty(len(ranks), dtype=np.int64)
    for now, p in enumerate(ranks):
        p = int(p)
        x = lst[p]
        out[now] = x
        _update(lst, pos, last, prev, x, p, now)
    return out


def _brute_force(seq, alphabet: int) -> list[int]:
    """Literal transcription of the rule (counts requests in the history)."""
    lst, hist, out = list(range(alphabet)), [], []
    for x in seq:
        p = lst.index(x)
        out.append(p)
        if x in hist:
            since = hist[len(hist) - 1 - hist[::-1].index(x) + 1:]
            for i in range(p):
                if since.count(lst[i]) <= 1:
                    lst.insert(i, lst.pop(p))
                    break
        hist.append(x)
    return out


if __name__ == "__main__":
    # Hand-checkable cases with initial list A, B, C = 0, 1, 2.
    cases = {"ABAB": [0, 1, 0, 1], "ABBA": [0, 1, 1, 1], "CABAC": [2, 0, 1, 0, 2]}
    for s, expected in cases.items():
        got = timestamp_encode(["ABC".index(ch) for ch in s], 3).tolist()
        print(f"{s}: {got}  expected {expected}  ok={got == expected}")

    # Fast version == literal rule, and decode inverts encode, on random inputs.
    rng = np.random.default_rng(0)
    ok_bf = ok_dec = True
    differs_from_mtf = False
    for _ in range(300):
        A = int(rng.integers(2, 12))
        seq = rng.integers(0, A, int(rng.integers(1, 60))).tolist()
        r = timestamp_encode(seq, A)
        ok_bf &= r.tolist() == _brute_force(seq, A)
        ok_dec &= timestamp_decode(r, A).tolist() == seq
        lst, mtf = list(range(A)), []
        for x in seq:
            p = lst.index(x); mtf.append(p); lst.insert(0, lst.pop(p))
        differs_from_mtf |= mtf != r.tolist()
    print("matches literal rule:", ok_bf, "| decode exact:", ok_dec,
          "| differs from MTF on some inputs:", differs_from_mtf)
