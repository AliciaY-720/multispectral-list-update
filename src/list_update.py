def mtf_encode(sequence, initial_list):
    items = list(initial_list)
    positions = []

    for value in sequence:
        index = items.index(value)
        positions.append(index)

        items.pop(index)
        items.insert(0, value)

    return positions

def mtf_decode(positions, initial_list):
    items = list(initial_list)
    sequence = []

    for index in positions:
        value = items[index]
        sequence.append(value)

        items.pop(index)
        items.insert(0, value)

    return sequence

class FenwickTree:
    def __init__(self, size):
        self.size = size
        self.tree = [0] * (size + 1)

    def update(self, index, delta):
        while index <= self.size:
            self.tree[index] += delta
            index += index & -index

    def prefix_sum(self, index):
        result = 0
        while index > 0:
            result += self.tree[index]
            index -= index & -index
        return result

def mtf_encode_fast(sequence, alphabet_size=65536):
    n = len(sequence)
    m = alphabet_size

    fenwick = FenwickTree(n + m)

    # Initial list: [0, 1, ..., m-1]
    # Reserve positions 1...n for future moves to front.
    positions = [n + i + 1 for i in range(m)]

    for pos in positions:
        fenwick.update(pos, 1)

    result = []
    front = n

    for value in sequence:
        value = int(value)

        old_pos = positions[value]

        # Number of items before the requested item (0-based).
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
    n = len(encoded)
    m = alphabet_size

    fenwick = FenwickTree(n + m)

    # Same initial ordering as mtf_encode_fast()
    positions = [n + i + 1 for i in range(m)]

    for pos in positions:
        fenwick.update(pos, 1)

    # Map occupied positions back to symbol values
    position_to_value = {
        pos: value for value, pos in enumerate(positions)
    }

    result = []
    front = n

    for rank in encoded:
        rank = int(rank)

        if not 0 <= rank < m:
            raise ValueError(f"Invalid MTF rank: {rank}")

        # Find the physical position of the (rank + 1)-th
        # occupied item in the Fenwick Tree.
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

        # Remove from old position
        fenwick.update(old_pos, -1)

        # Move to front
        position_to_value[front] = value
        fenwick.update(front, 1)

        front -= 1

    return result