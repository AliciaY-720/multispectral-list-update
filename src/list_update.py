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