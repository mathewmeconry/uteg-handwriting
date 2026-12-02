"""
Digits written by Swiss and other European hands: a 1 with a long upstroke, a 7 with a bar, which
MNIST barely has. From a Kaggle dataset (CC0) of photos, one folder per digit (`0` to `9`), each a
pen digit on white paper, often with the edge of its box at the border.

    uv run prepare-european <dataset folder>

writes data/european.npz: the digits cut to their ink, as MNIST is, 28 pixels on the longer side.
"""

import sys
from pathlib import Path

import numpy as np
from PIL import Image

OUT = Path("data/european.npz")
SIZE = 28
EDGE = 0.07
"""Of each side, how much is left out: where the box's edges are."""


def ink_of(path: Path) -> np.ndarray | None:
    """The digit of a photo cut to its ink, ink 1, the longer side SIZE pixels, or None."""
    gray = np.asarray(Image.open(path).convert("L"), np.float32) / 255
    paper = np.percentile(gray, 90)
    ink = np.clip((paper - gray) / max(paper * 0.5, 1e-3), 0, 1)
    ink[ink < 0.25] = 0
    height, width = ink.shape
    my, mx = round(EDGE * height), round(EDGE * width)
    ink[:my], ink[-my:], ink[:, :mx], ink[:, -mx:] = 0, 0, 0, 0
    rows, columns = np.nonzero(ink > 0.3)
    if len(rows) < 20:
        return None
    cut = ink[rows.min() : rows.max() + 1, columns.min() : columns.max() + 1]
    scale = SIZE / max(cut.shape)
    size = (max(1, round(cut.shape[1] * scale)), max(1, round(cut.shape[0] * scale)))
    small = Image.fromarray((cut * 255).astype(np.uint8)).resize(size, Image.Resampling.BOX)
    image = np.zeros((SIZE, SIZE), np.uint8)
    image[: size[1], : size[0]] = np.asarray(small)
    return image


def main():
    folder = Path(sys.argv[1])
    images, labels = [], []
    for digit in range(10):
        for path in sorted((folder / str(digit)).glob("*.jpg")):
            image = ink_of(path)
            if image is not None:
                images.append(image)
                labels.append(digit)
    OUT.parent.mkdir(exist_ok=True)
    np.savez_compressed(OUT, images=np.stack(images), labels=np.array(labels, np.uint8))
    print(f"{len(images)} digits in {OUT}")


def load_european(path: Path = OUT) -> list[list[np.ndarray]]:
    """As load_mnist: the digits cut to their ink, as float images, one list per digit."""
    stored = np.load(path)
    digits: list[list[np.ndarray]] = [[] for _ in range(10)]
    for image, label in zip(stored["images"], stored["labels"]):
        rows, columns = np.nonzero(image > 76)
        cut = image[rows.min() : rows.max() + 1, columns.min() : columns.max() + 1]
        digits[label].append(cut.astype(np.float32) / 255)
    return digits
