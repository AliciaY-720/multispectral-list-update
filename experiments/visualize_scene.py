from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


def normalize_for_display(img, low=1, high=99):
    """
    Percentile-based normalization for visualization.
    This avoids a few very bright/dark pixels dominating the display range.
    """
    img = img.astype(np.float32)

    lo = np.percentile(img, low)
    hi = np.percentile(img, high)

    if hi <= lo:
        return np.zeros_like(img, dtype=np.float32)

    img = (img - lo) / (hi - lo)
    return np.clip(img, 0, 1)


def show_all_channels(data, save_path):
    """
    Save all 16 channels as a 4x4 grayscale grid.
    """
    fig = plt.figure(figsize=(12, 12))

    for i in range(data.shape[2]):
        ax = fig.add_subplot(4, 4, i + 1)

        channel = normalize_for_display(data[:, :, i])

        ax.imshow(channel, cmap="gray")
        ax.set_title(f"ch{i}")
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def show_mean_image(data, save_path):
    """
    Average all spectral channels to create a simple grayscale visualization.
    This is only for visually checking the scene.
    """
    mean_img = data.mean(axis=2)
    mean_img = normalize_for_display(mean_img)

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(1, 1, 1)

    ax.imshow(mean_img, cmap="gray")
    ax.set_title("Mean over 16 channels")
    ax.axis("off")

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def show_pseudo_rgb(data, save_path, channels=(0, 5, 10)):
    """
    Create a pseudo-RGB visualization using three selected channels.

    Note:
    This is NOT necessarily natural RGB.
    It is only a visualization using three multispectral channels.
    """
    r = normalize_for_display(data[:, :, channels[0]])
    g = normalize_for_display(data[:, :, channels[1]])
    b = normalize_for_display(data[:, :, channels[2]])

    rgb = np.stack([r, g, b], axis=-1)

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(1, 1, 1)

    ax.imshow(rgb)
    ax.set_title(f"Pseudo-RGB from channels {channels}")
    ax.axis("off")

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    # --------------------------------------------------
    # Change only this path when testing another image.
    # --------------------------------------------------
    npy_path = Path(
        "data/scene01_position01_view01_ms.npy"
    )

    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    # --------------------------------------------------
    # Load data
    # --------------------------------------------------
    data = np.load(npy_path)

    print("File:", npy_path.name)
    print("Shape:", data.shape)
    print("Dtype:", data.dtype)
    print("Min:", data.min())
    print("Max:", data.max())

    # Basic sanity check
    if data.ndim != 3:
        raise ValueError(
            f"Expected a 3D multispectral array, but got shape {data.shape}"
        )

    if data.shape[2] != 16:
        print(
            f"Warning: expected 16 channels, "
            f"but found {data.shape[2]}"
        )

    # --------------------------------------------------
    # Use the full original filename stem so scene,
    # position, and view are preserved.
    #
    # Example:
    # scene01_position01_view01_ms.npy
    # -> scene01_position01_view01_ms
    # --------------------------------------------------
    stem = npy_path.stem

    all_channels_path = (
        results_dir / f"{stem}_all_channels.png"
    )

    mean_path = (
        results_dir / f"{stem}_mean.png"
    )

    pseudo_rgb_path = (
        results_dir / f"{stem}_pseudo_rgb.png"
    )

    # --------------------------------------------------
    # Generate visualizations
    # --------------------------------------------------
    show_all_channels(
        data,
        all_channels_path
    )

    show_mean_image(
        data,
        mean_path
    )

    show_pseudo_rgb(
        data,
        pseudo_rgb_path,
        channels=(14, 7, 2)
    )

    # --------------------------------------------------
    # Report saved files
    # --------------------------------------------------
    print("\nSaved visualizations:")

    print(
        " -",
        all_channels_path
    )

    print(
        " -",
        mean_path
    )

    print(
        " -",
        pseudo_rgb_path
    )


if __name__ == "__main__":
    main()