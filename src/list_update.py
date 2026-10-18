"""Reference and optimized Move-to-Front (MTF) utilities.

MTF is a locality-preserving transform: whenever a symbol is referenced, it is
moved to the front of the active list, so the next time the same symbol appears
it is likely to receive a very small rank.  In this project, the goal is to
measure whether a traversal of multispectral data produces highly repetitive
local neighborhoods that MTF can compress effectively.
"""


def mtf_encode(sequence, initial_list):
    """Return the reference MTF rank sequence for a symbol stream.

    This is the simplest specification of the transform: maintain a list of
    symbols in current priority order, find the requested value, emit its index,
    then move that value to the front.  It is easy to reason about and useful as
    a correctness reference, but it is not the implementation used for large
    experiments because each lookup is O(n).
    """
    items = list(initial_list)
    positions = []

    for value in sequence:
        index = items.index(value)
        positions.append(index)

        items.pop(index)
        items.insert(0, value)

    return positions


def mtf_decode(positions, initial_list):
    """Invert the reference MTF rank stream back to its original values."""
    items = list(initial_list)
    sequence = []

    for index in positions:
        value = items[index]
        sequence.append(value)

        items.pop(index)
        items.insert(0, value)

    return sequence


class FenwickTree:
    """Fenwick tree (Binary Indexed Tree) for efficient prefix-sum updates.

    In the fast MTF implementation, the active ordering is encoded as a set of
    occupied physical slots rather than a Python list.  The Fenwick tree tracks
    occupancy counts so we can answer: "how many items appear before this one?"
    in O(log n).  This lets the encoder and decoder locate a symbol by rank
    without scanning the whole list, which is the crucial performance win.
    """

    def __init__(self, size):
        self.size = size
        self.tree = [0] * (size + 1)

    def update(self, index, delta):
        """Add ``delta`` at the indexed slot and propagate the change upward."""
        while index <= self.size:
            self.tree[index] += delta
            index += index & -index

    def prefix_sum(self, index):
        """Return the total occupied count in the prefix [1, index]."""
        result = 0
        while index > 0:
            result += self.tree[index]
            index -= index & -index
        return result


def mtf_encode_fast(sequence, alphabet_size=65536):
    """Encode a sequence using an O(log n) Fenwick-tree implementation.

    The runtime representation keeps a current ordering of symbols via a physical
    position for each symbol value.  Each occupied position is marked with a 1 in
    the Fenwick tree, so the encoder can recover the number of symbols before a
    requested value by querying the prefix sum at that slot.  This reproduces
    the exact MTF semantics while avoiding the quadratic behavior of repeated
    linear scans over the active list.
    """
    n = len(sequence)
    m = alphabet_size

    fenwick = FenwickTree(n + m)

    # Initial ordering is [0, 1, ..., m-1].  The first n slots are left as a
    # reserved front region so moved-to-front values can be inserted without
    # disturbing the occupancy logic for the remaining symbols.
    positions = [n + i + 1 for i in range(m)]

    for pos in positions:
        fenwick.update(pos, 1)

    result = []
    front = n

    for value in sequence:
        value = int(value)

        old_pos = positions[value]

        # Number of items before the requested value (0-based).  The rank is the
        # count of occupied positions strictly before the current slot.
        rank = fenwick.prefix_sum(old_pos) - 1
        result.append(rank)

        # Remove the item from its old position.
        fenwick.update(old_pos, -1)

        # Move it to the front.
        positions[value] = front
        fenwick.update(front, 1)

        front -= 1

    return result


def mtf_decode_fast(encoded, alphabet_size=65536):
    """Decode a fast-MTF rank stream back to the original values.

    The inverse direction is subtle: given a rank, we must find the physical
    slot holding the (rank + 1)-th occupied entry in the current ordering.  The
    Fenwick tree stores occupancy counts, so a rank-to-position lookup can be
    performed by descending the tree's highest set bits.  This is the mirror of
    the encoder's prefix-sum logic and is the key to efficient round-tripping.
    """
    n = len(encoded)
    m = alphabet_size

    fenwick = FenwickTree(n + m)

    # Same initial ordering as mtf_encode_fast().
    positions = [n + i + 1 for i in range(m)]

    for pos in positions:
        fenwick.update(pos, 1)

    # Map occupied positions back to symbol values.
    position_to_value = {
        pos: value for value, pos in enumerate(positions)
    }

    result = []
    front = n

    for rank in encoded:
        rank = int(rank)

        if not 0 <= rank < m:
            raise ValueError(f"Invalid MTF rank: {rank}")

        # Find the physical position of the (rank + 1)-th occupied item in the
        # Fenwick tree.  This is the inverse of prefix-sum lookup.
        target = rank + 1
        pos = 0
        bit = 1 << (fenwick.size.bit_length() - 1)

        while bit:
            next_pos = pos + bit

            if (
                next_pos <= fenwick.size
                and fenwick.tree[next_pos] < target
            ):
                target -= fenwick.tree[next_pos]
                pos = next_pos

            bit >>= 1

        old_pos = pos + 1
        value = position_to_value.pop(old_pos)

        result.append(value)

        # Remove from old position.
        fenwick.update(old_pos, -1)

        # Move to front.
        position_to_value[front] = value
        fenwick.update(front, 1)

        front -= 1

    return result