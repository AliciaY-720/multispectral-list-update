"""
Tiled true 3D Hilbert linearization for multispectral cubes.

Research note
-------------
Goal: a third traversal, alongside BIP and BSQ, that preserves locality jointly
in the two spatial axes and the spectral axis.

Following Kamali's suggestion, the (H, W, C) cube with C = 16 is cut into
non-overlapping 16 x 16 x 16 tiles. Inside each tile we visit the 4096 samples
in 3D Hilbert order; the tiles themselves are visited in raster order
(row of tiles, then column of tiles). For the full image (1440, 2160, 16) this
gives 90 x 135 = 12,150 tiles with no padding.

This is a *tiled* Hilbert traversal, not one global Hilbert curve: at a tile
boundary the sequence jumps from the exit corner of one tile to the entry
corner of the next. The jump is O(1) per 4096 requests.

Implementation choices
----------------------
* Index -> coordinates uses Skilling's algorithm (J. Skilling, "Programming
  the Hilbert curve", AIP Conf. Proc. 707, 2004). It works for any dimension
  using only bit operations. We only need it for 4096 indices, so speed is
  irrelevant; we compute it once and cache a permutation of length 4096.
* Linearization never builds a global argsort. We reshape the cube into an
  array of shape (num_tiles, 4096) whose rows are tiles in plain (y, x, c)
  order, then apply the same 4096-permutation to every row. Memory cost is one
  copy of the data.

Coordinate convention (used everywhere in this file)
----------------------------------------------------
Hilbert axis 0 -> y (row), axis 1 -> x (column), axis 2 -> c (channel).
Inside a tile the plain flat index is  y * s*s + x * s + c  (s = tile side),
which is exactly NumPy's C-order for a tile of shape (s, s, s).

Validation (see run_self_tests)
-------------------------------
1. The order is a permutation of 0 .. s^3 - 1.
2. Every step changes exactly one coordinate by exactly 1 (Manhattan distance
   1). Morton / Z-order fails this test, so it separates Hilbert from Morton.
3. Every aligned block of 8^k consecutive indices fills a sub-cube of side
   2^k. This is the recursive property the 2019 Theorem 1 proof relies on.
4. The number of steps along y, x and c is reported (should be roughly equal).
5. linearize -> delinearize reproduces the input bit-exactly.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np


# ---------------------------------------------------------------------------
# 1. Hilbert index -> coordinates (Skilling 2004)
# ---------------------------------------------------------------------------

def _index_to_transpose(h: int, bits: int, ndims: int) -> list[int]:
    """Spread the bits of a Hilbert index h into Skilling's "transpose" form.

    The index has ndims * bits bits. Reading h from its most significant bit,
    the bits are dealt round-robin to X[0], X[1], ..., X[ndims-1], then again
    to X[0], ... . So the top bit of h becomes the top bit of X[0], the next
    bit the top bit of X[1], and so on.
    """
    X = [0] * ndims
    total = ndims * bits
    for k in range(total):
        bit = (h >> (total - 1 - k)) & 1
        axis = k % ndims
        level = bits - 1 - (k // ndims)
        X[axis] |= bit << level
    return X


def _transpose_to_axes(X: list[int], bits: int, ndims: int) -> list[int]:
    """Skilling's TransposetoAxes: transpose form -> actual coordinates.

    Step 1 (Gray decode) turns the reflected binary Gray code back into
    ordinary binary along the interleaved bit string.
    Step 2 (undo excess work) applies, level by level from fine to coarse,
    the rotations / reflections that make each sub-cube's path start where the
    previous sub-cube's path ended. This is what distinguishes Hilbert from a
    plain Gray-code (or Morton) ordering.
    """
    X = list(X)
    N = 2 << (bits - 1)

    # Gray decode by H ^ (H / 2), done on the interleaved representation.
    t = X[ndims - 1] >> 1
    for i in range(ndims - 1, 0, -1):
        X[i] ^= X[i - 1]
    X[0] ^= t

    # Undo excess work (exchange / invert low bits).
    Q = 2
    while Q != N:
        P = Q - 1
        for i in range(ndims - 1, -1, -1):
            if X[i] & Q:
                X[0] ^= P                      # invert low bits of axis 0
            else:
                t = (X[0] ^ X[i]) & P          # exchange low bits of 0 and i
                X[0] ^= t
                X[i] ^= t
        Q <<= 1
    return X


def hilbert_index_to_coords(h: int, bits: int, ndims: int = 3) -> tuple[int, ...]:
    """Coordinates of the h-th point on the Hilbert curve in a (2^bits)^ndims grid."""
    return tuple(_transpose_to_axes(_index_to_transpose(h, bits, ndims), bits, ndims))


@lru_cache(maxsize=None)
def hilbert_coords(bits: int, ndims: int = 3) -> np.ndarray:
    """All curve points in visiting order, shape (2^(bits*ndims), ndims).

    Row k holds (y, x, c) of the k-th visited cell when ndims == 3.
    """
    n = 1 << (bits * ndims)
    out = np.array([hilbert_index_to_coords(h, bits, ndims) for h in range(n)],
                   dtype=np.int64)
    out.setflags(write=False)
    return out


@lru_cache(maxsize=None)
def tile_permutation(side: int = 16) -> np.ndarray:
    """perm[k] = plain flat index (y*s*s + x*s + c) of the k-th Hilbert cell.

    tile_flat[perm] is the tile read in Hilbert order.
    """
    bits = side.bit_length() - 1
    if side != 1 << bits:
        raise ValueError(f"tile side must be a power of two, got {side}")
    yxc = hilbert_coords(bits, 3)
    perm = yxc[:, 0] * side * side + yxc[:, 1] * side + yxc[:, 2]
    perm.setflags(write=False)
    return perm


# ---------------------------------------------------------------------------
# 2. Tiled linearization of an (H, W, C) cube and its exact inverse
# ---------------------------------------------------------------------------

def _check_shape(shape: tuple[int, int, int], side: int) -> None:
    H, W, C = shape
    if C != side:
        raise ValueError(f"channel count {C} must equal tile side {side}")
    if H % side or W % side:
        raise ValueError(f"H={H}, W={W} must be multiples of tile side {side}")


def _to_tiles(data: np.ndarray, side: int) -> np.ndarray:
    """(H, W, C) -> (num_tiles, side^3); tiles in raster order, each in (y,x,c) C-order."""
    H, W, C = data.shape
    th, tw = H // side, W // side
    return (data.reshape(th, side, tw, side, C)
                .transpose(0, 2, 1, 3, 4)      # (ty, tx, y, x, c)
                .reshape(th * tw, side ** 3))


def _from_tiles(tiles: np.ndarray, shape: tuple[int, int, int], side: int) -> np.ndarray:
    """Inverse of _to_tiles."""
    H, W, C = shape
    th, tw = H // side, W // side
    return (tiles.reshape(th, tw, side, side, C)
                 .transpose(0, 2, 1, 3, 4)     # (ty, y, tx, x, c)
                 .reshape(H, W, C))


def hilbert3d_linearize(data: np.ndarray, side: int = 16) -> np.ndarray:
    """Request sequence: tiles in raster order, 3D Hilbert order inside each tile."""
    _check_shape(data.shape, side)
    perm = tile_permutation(side)
    return _to_tiles(data, side)[:, perm].reshape(-1)


def hilbert3d_delinearize(seq: np.ndarray, shape: tuple[int, int, int],
                          side: int = 16) -> np.ndarray:
    """Exact inverse of hilbert3d_linearize."""
    _check_shape(shape, side)
    perm = tile_permutation(side)
    inv = np.empty_like(perm)
    inv[perm] = np.arange(perm.size)
    tiles = seq.reshape(-1, side ** 3)[:, inv]
    return _from_tiles(tiles, shape, side)


# ---------------------------------------------------------------------------
# 2b. Globally embedded 3D Hilbert ordering (the partner's variant)
# ---------------------------------------------------------------------------
#
# Research note: instead of tiling, embed the whole (H, W, C) box in the
# smallest 2^bits cube that contains it, compute the Hilbert index of every
# real voxel, and visit voxels in increasing index (padding voxels are simply
# never visited, so they cost nothing to encode).
#
# Because C = 16 and the box starts at the origin, every aligned 16^3 sub-cube
# of the big curve lies either fully inside the data slab or fully outside it.
# The Hilbert curve visits each aligned sub-cube contiguously, so this ordering
# is ALSO a sequence of complete 16^3 Hilbert tiles. It differs from
# hilbert3d_linearize in two ways only:
#   * tiles are visited in (coarse) Hilbert order instead of raster order, so
#     consecutive tiles are usually spatial neighbours;
#   * the orientation of the curve inside a tile changes from tile to tile.
# Comparing the two isolates the question "does the tile order matter?".

def _axes_to_index(coords: np.ndarray, bits: int) -> np.ndarray:
    """Vectorised Skilling AxestoTranspose + bit interleave: (N, 3) -> (N,) indices.

    This is the exact inverse of hilbert_index_to_coords, applied to many
    points at once with NumPy boolean masks instead of Python branches.
    """
    X = [coords[:, i].astype(np.int64).copy() for i in range(3)]
    n = 3

    # Inverse undo: apply the rotations / reflections from coarse to fine.
    Q = 1 << (bits - 1)
    while Q > 1:
        P = Q - 1
        for i in range(n):
            hit = (X[i] & Q) != 0
            X[0] = np.where(hit, X[0] ^ P, X[0])          # invert
            t = np.where(hit, 0, (X[0] ^ X[i]) & P)        # exchange
            X[0] ^= t
            X[i] ^= t
        Q >>= 1

    # Gray encode.
    for i in range(1, n):
        X[i] ^= X[i - 1]
    t = np.zeros_like(X[0])
    Q = 1 << (bits - 1)
    while Q > 1:
        t = np.where((X[n - 1] & Q) != 0, t ^ (Q - 1), t)
        Q >>= 1
    for i in range(n):
        X[i] ^= t

    # Interleave the transpose form into one integer (MSB of X[0] first).
    h = np.zeros_like(X[0])
    for level in range(bits - 1, -1, -1):
        for i in range(n):
            h = (h << 1) | ((X[i] >> level) & 1)
    return h


@lru_cache(maxsize=None)
def global_order(shape: tuple[int, int, int]) -> np.ndarray:
    """Flat (C-order) indices of an (H, W, C) box in global Hilbert order."""
    H, W, C = shape
    bits = max(1, int(np.ceil(np.log2(max(H, W, C)))))
    y, x, c = np.meshgrid(np.arange(H), np.arange(W), np.arange(C), indexing="ij")
    coords = np.stack([y.ravel(), x.ravel(), c.ravel()], axis=1)
    order = np.argsort(_axes_to_index(coords, bits), kind="stable")
    order.setflags(write=False)
    return order


def hilbert3d_global_linearize(data: np.ndarray) -> np.ndarray:
    """Request sequence along the globally embedded 3D Hilbert curve."""
    return data.reshape(-1)[global_order(data.shape)]


def hilbert3d_global_delinearize(seq: np.ndarray, shape: tuple[int, int, int]) -> np.ndarray:
    """Exact inverse of hilbert3d_global_linearize."""
    out = np.empty(int(np.prod(shape)), dtype=seq.dtype)
    out[global_order(tuple(shape))] = seq
    return out.reshape(shape)


# ---------------------------------------------------------------------------
# 3. Diagnostics used for the "predict before running" step
# ---------------------------------------------------------------------------

def axis_step_counts(coords: np.ndarray) -> dict[str, int]:
    """How many consecutive steps of a path move along y, x and c."""
    d = np.abs(np.diff(coords, axis=0))
    return {"y": int((d[:, 0] > 0).sum()),
            "x": int((d[:, 1] > 0).sum()),
            "c": int((d[:, 2] > 0).sum())}


def neighbor_change_rates(data: np.ndarray) -> dict[str, float]:
    """p_y, p_x, p_c: fraction of grid-adjacent pairs whose values differ.

    These are properties of the data only. Combined with a traversal's step
    mix (a_y, a_x, a_c) they predict the change count R of that traversal:
        R / N  ~  a_y * p_y + a_x * p_x + a_c * p_c
    (ignoring the few non-unit jumps at row / tile boundaries).
    """
    return {"y": float((data[1:, :, :] != data[:-1, :, :]).mean()),
            "x": float((data[:, 1:, :] != data[:, :-1, :]).mean()),
            "c": float((data[:, :, 1:] != data[:, :, :-1]).mean())}


def change_count(seq: np.ndarray) -> int:
    """R = number of t >= 1 with seq[t] != seq[t-1]."""
    return int((seq[1:] != seq[:-1]).sum())


# ---------------------------------------------------------------------------
# 4. Self tests
# ---------------------------------------------------------------------------

def _check_permutation(coords: np.ndarray, side: int) -> bool:
    flat = coords[:, 0] * side * side + coords[:, 1] * side + coords[:, 2]
    return bool(np.array_equal(np.sort(flat), np.arange(side ** 3)))


def _check_unit_steps(coords: np.ndarray) -> bool:
    return bool((np.abs(np.diff(coords, axis=0)).sum(axis=1) == 1).all())


def _check_subcubes(coords: np.ndarray, bits: int) -> bool:
    """Every aligned block of 8^k consecutive points is a sub-cube of side 2^k."""
    for k in range(1, bits + 1):
        block = 8 ** k
        for start in range(0, len(coords), block):
            c = coords[start:start + block]
            span = c.max(axis=0) - c.min(axis=0) + 1
            if not (span == 2 ** k).all():
                return False
    return True


def run_self_tests(side: int = 16) -> None:
    bits = side.bit_length() - 1

    print("Order-1 (2x2x2) path, as (y, x, c) -- compare with your hand derivation:")
    for k, p in enumerate(hilbert_coords(1)):
        print(f"  {k}: {tuple(int(v) for v in p)}")

    for b in range(1, bits + 1):
        s = 1 << b
        coords = hilbert_coords(b)
        print(f"\n{s}x{s}x{s} ({len(coords)} cells)")
        print("  permutation        :", _check_permutation(coords, s))
        print("  unit steps         :", _check_unit_steps(coords))
        print("  aligned sub-cubes  :", _check_subcubes(coords, b))
        print("  steps along y/x/c  :", axis_step_counts(coords))

    # Morton (Z-order) as a negative control: it must FAIL the unit-step test.
    m = np.array([[sum(((h >> (3 * i + 2 - a)) & 1) << i for i in range(bits))
                   for a in range(3)] for h in range(side ** 3)])
    print(f"\nMorton control, unit steps (expected False): {_check_unit_steps(m)}")

    # Roundtrip on a synthetic uint16 cube with a 2x2 tile grid (like a 32x32x16 crop)
    # and on a non-square tile grid, to catch any transpose mix-up between H and W.
    rng = np.random.default_rng(0)
    for shape in [(2 * side, 2 * side, side), (3 * side, 5 * side, side)]:
        x = rng.integers(0, 65536, size=shape, dtype=np.uint16)
        seq = hilbert3d_linearize(x, side)
        ok = np.array_equal(hilbert3d_delinearize(seq, shape, side), x)
        print(f"Roundtrip {shape}: {ok}  (dtype kept: {seq.dtype == x.dtype})")

    # Global variant: (a) the vectorised coords -> index map inverts index -> coords,
    # (b) every block of 4096 consecutive voxels is one complete 16^3 tile,
    # (c) exact roundtrip on a non-square box.
    for b in range(1, bits + 1):
        inv_ok = np.array_equal(_axes_to_index(hilbert_coords(b), b),
                                np.arange(8 ** b))
        print(f"Global index inverts curve, {1 << b}^3: {inv_ok}")
    shape = (3 * side, 5 * side, side)
    order = global_order(shape)
    yxc = np.stack(np.unravel_index(order, shape), axis=1)
    span = (lambda B: B.max(1) - B.min(1) + 1)(yxc.reshape(-1, side ** 3, 3))
    jumps = int((np.abs(np.diff(yxc, axis=0)).sum(1) != 1).sum())
    print(f"Global {shape}: every {side ** 3}-block is a full tile: {bool((span == side).all())}, "
          f"non-unit steps: {jumps} (tiles: {span.shape[0]})")
    x = rng.integers(0, 65536, size=shape, dtype=np.uint16)
    print("Global roundtrip:",
          np.array_equal(hilbert3d_global_delinearize(hilbert3d_global_linearize(x), shape), x))

    # The first tile's sequence must equal reading x[y, x, c] along the curve.
    x = rng.integers(0, 65536, size=(side, 2 * side, side), dtype=np.uint16)
    seq = hilbert3d_linearize(x, side)
    c = hilbert_coords(bits)
    direct = x[c[:, 0], c[:, 1], c[:, 2]]
    print("First tile matches direct curve read:", np.array_equal(seq[:side ** 3], direct))


if __name__ == "__main__":
    run_self_tests()
