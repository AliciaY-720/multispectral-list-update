"""find_valid_crop.py - largest axis-aligned rectangle with no background pixels.

A background pixel is one whose whole spectrum equals --bg-value in every band
(after the uint16 offset, the original no-data value 0 becomes the offset, e.g.
420 for Forest, 458 for Urban).  Prints the --crop argument for run_final.py.

Run from the repository root:
    python -m experiments.find_valid_crop data/forest_uint16.npy --bg-value 420
    python -m experiments.find_valid_crop data/urban_uint16.npy --bg-value 458 --png figures/urban_valid_crop.png
"""
import argparse

import numpy as np


def background_mask(cube, bg_value):
    return np.all(cube == bg_value, axis=2)


def largest_rectangle(valid):
    """Largest all-True rectangle in a 2-D boolean array (histogram + stack, O(H*W)).
    Returns (y0, y1, x0, x1) with y1/x1 exclusive."""
    h, w = valid.shape
    heights = np.zeros(w + 1, dtype=np.int64)   # extra 0 column flushes the stack
    best = (0, 0, 0, 0, 0)                      # area, y0, y1, x0, x1
    for y in range(h):
        heights[:w] = np.where(valid[y], heights[:w] + 1, 0)
        stack = []
        hl = heights.tolist()
        for x in range(w + 1):
            start = x
            while stack and stack[-1][1] >= hl[x]:
                sx, sh = stack.pop()
                area = sh * (x - sx)
                if area > best[0]:
                    best = (area, y - sh + 1, y + 1, sx, x)
                start = sx
            stack.append((start, hl[x]))
    return best[1:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npy")
    ap.add_argument("--bg-value", type=int, required=True,
                    help="uint16 value of background pixels in every band (= offset)")
    ap.add_argument("--png", help="optional: save the mask with the rectangle drawn")
    args = ap.parse_args()

    cube = np.load(args.npy, mmap_mode="r")
    bg = background_mask(cube, args.bg_value)
    print(f"shape {cube.shape}, background pixels {bg.mean() * 100:.4f}%")
    y0, y1, x0, x1 = largest_rectangle(~bg)
    h, w = y1 - y0, x1 - x0
    n = h * w * cube.shape[2]
    print(f"largest background-free rectangle: rows {y0}:{y1}, cols {x0}:{x1} "
          f"({h} x {w}, {h * w / bg.size * 100:.1f}% of the image, {n:,} symbols)")
    assert not bg[y0:y1, x0:x1].any()
    print(f"--crop {y0},{y1},{x0},{x1}")

    if args.png:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle
        fig, ax = plt.subplots(figsize=(8, 8 * bg.shape[0] / bg.shape[1]))
        ax.imshow(~bg, cmap="gray", interpolation="nearest")
        ax.add_patch(Rectangle((x0 - 0.5, y0 - 0.5), w, h, fill=False, ec="red", lw=2))
        ax.set_title("valid pixels (white) and largest background-free crop (red)")
        ax.axis("off")
        fig.savefig(args.png, dpi=150, bbox_inches="tight")
        print(f"saved {args.png}")


if __name__ == "__main__":
    main()
