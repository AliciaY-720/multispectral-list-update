
"""Verify empirical Shannon entropy with simple known distributions."""

from src.metrics import empirical_entropy


def main():
    """Check entropy values for three small symbol sequences."""

    # A constant sequence has zero entropy.
    print(empirical_entropy([0, 0, 0, 0]))

    # Two equally frequent symbols have entropy of one bit.
    print(empirical_entropy([0, 1, 0, 1]))

    # Unequal symbol frequencies produce entropy below one bit.
    print(empirical_entropy([0, 0, 0, 1]))


if __name__ == "__main__":
    main()
