"""
Grades drawn from MNIST digits as judges write them: one or two whole digits, often a point or
comma, up to three decimals, digits that touch or lean into each other. Drawn as the strips of
uteg-v3 look after its lines are removed and the slant undone: ink 1, cut to the writing, HEIGHT
rows.
"""

import gzip
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import IterableDataset, get_worker_info

from .model import HEIGHT
from .strips import read_pgm

DIGIT = 20
"""Height of a digit while drawing, as in MNIST."""
STRIP_ABOVE = 0.15
STRIP_BELOW = 0.35
"""As in uteg-v3's strip(): of the digits' height, what a strip has above and below them."""


def load_mnist(folder: Path) -> list[np.ndarray]:
    """The training digits of MNIST, cut to their ink, as one list of float images per digit."""

    def read(name: str, offset: int) -> np.ndarray:
        return np.frombuffer(gzip.open(folder / name).read(), np.uint8, offset=offset)

    images = read("train-images-idx3-ubyte.gz", 16).reshape(-1, 28, 28)
    labels = read("train-labels-idx1-ubyte.gz", 8)
    digits: list[list[np.ndarray]] = [[] for _ in range(10)]
    for image, label in zip(images, labels):
        rows, columns = np.nonzero(image > 76)
        cut = image[rows.min() : rows.max() + 1, columns.min() : columns.max() + 1]
        digits[label].append(cut.astype(np.float32) / 255)
    return digits


def load_digits(folders: list[Path]) -> list[list[np.ndarray]]:
    """
    The single digits uteg-v3 cut from the folders' cells (`digits/<name>-<index>-<digit>.pgm`),
    as one list of float images per digit, like MNIST's.
    """
    digits: list[list[np.ndarray]] = [[] for _ in range(10)]
    for folder in folders:
        for path in (folder / "digits").glob("*.pgm"):
            image = torch.from_numpy(read_pgm(path).astype(np.float32) / 255)
            small = resize(image, DIGIT, max(2, round(image.shape[1] * DIGIT / image.shape[0])))
            # Pen strokes are thin: shrunk to MNIST's size they turn faint, and the thinning in
            # draw() would wipe them out. As full ink they are as thick as MNIST's at the least.
            ink = small[small > 0.05]
            if len(ink) == 0:
                continue
            small = (small / torch.quantile(ink, 0.75)).clamp(0, 1)
            digits[int(path.stem.rsplit("-", 1)[1])].append(small.numpy())
    if not all(digits):
        raise ValueError("every digit needs at least one image; run export:strips again")
    return digits


def grade_text(rng: np.random.Generator) -> str:
    if rng.random() < 0.08:
        return str(rng.choice(["10", "10.0", "10.00", "1000"]))
    whole = str(rng.choice(9, p=[0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.2, 0.18]) + 1)
    count = rng.choice(4, p=[0.12, 0.3, 0.48, 0.1])
    decimals = "".join(str(d) for d in rng.integers(0, 10, count))
    if count and rng.random() < 0.5:
        decimals = decimals[:-1] + str(rng.choice([0, 5]))
    point = "." if count and rng.random() < 0.85 else ""
    return whole + point + decimals


def resize(image: torch.Tensor, height: int, width: int) -> torch.Tensor:
    return F.interpolate(image[None, None], (height, width), mode="bilinear", antialias=True)[0, 0]


def draw(digits: list[np.ndarray], text: str, rng: np.random.Generator) -> torch.Tensor:
    """The strip of `text`, (1, HEIGHT, width)."""
    canvas = torch.zeros(3 * DIGIT, 8 * DIGIT)
    baseline = 2 * DIGIT
    x = DIGIT // 2
    # One writer per grade: their size and spacing vary a little from digit to digit.
    size = rng.uniform(0.85, 1.15)
    spacing = rng.normal(0.12, 0.12)
    # Many write the decimals smaller than the whole digits, on the same baseline.
    decimals = rng.uniform(0.6, 0.9) if rng.random() < 0.5 else 1.0
    if "." in text:
        whole = text.index(".")
    else:
        whole = 2 if text.startswith("10") else 1
    tops, bottoms = [], []
    for index, symbol in enumerate(text):
        if symbol == ".":
            x += int(rng.integers(-1, 4))
            radius = rng.uniform(1.0, 2.4)
            y = baseline - radius + rng.uniform(-1, 3)
            comma = rng.random() < 0.5
            # Some write the point raised, halfway up the digits.
            if not comma and rng.random() < 0.3:
                y -= rng.uniform(0.25, 0.5) * size * DIGIT
            ys, xs = torch.meshgrid(torch.arange(3 * DIGIT), torch.arange(8 * DIGIT), indexing="ij")
            dot = (ys - y) ** 2 + (xs - x - radius) ** 2 <= radius**2
            if comma:
                # A tail down and to the left of the dot.
                length, angle = rng.uniform(3, 7), rng.uniform(0.2, 0.8)
                for t in np.linspace(0, 1, 12):
                    cy = y + t * length * math.cos(angle)
                    cx = x + radius - t * length * math.sin(angle)
                    dot |= (ys - cy) ** 2 + (xs - cx) ** 2 <= (radius * 0.7) ** 2
            canvas = torch.maximum(canvas, dot.float())
            x += int(2 * radius + rng.integers(0, 5))
            continue
        pool = digits[int(symbol)]
        glyph = torch.from_numpy(pool[rng.integers(len(pool))])
        scale = size * rng.uniform(0.9, 1.1) * DIGIT / glyph.shape[0]
        if index >= whole:
            scale *= decimals
        height = max(4, round(glyph.shape[0] * scale))
        width = max(2, round(glyph.shape[1] * scale * rng.uniform(0.85, 1.15)))
        glyph = resize(glyph, height, width)
        top = baseline - height + int(rng.integers(-2, 3))
        tops.append(top)
        bottoms.append(top + height - 1)
        right = min(x + width, canvas.shape[1])
        canvas[top : top + height, x:right] = torch.maximum(
            canvas[top : top + height, x:right], glyph[:, : right - x]
        )
        gap = round((spacing + rng.normal(0, 0.08)) * DIGIT)
        x = max(x + 2, x + width + max(gap, -width // 3))
    top, bottom = min(tops), max(bottoms)

    # Pens mostly write thinner than MNIST: the higher the threshold, the thinner the strokes.
    canvas = (canvas > rng.uniform(0.2, 0.85)).float()[None, None]
    if rng.random() < 0.05:
        canvas = F.max_pool2d(canvas, 3, 1, 1)
    # What is left of the line under the cell when the digits cross it.
    if rng.random() < 0.3:
        y = round(bottom + rng.uniform(0, STRIP_BELOW) * (bottom - top + 1))
        start = int(rng.integers(0, x))
        end = int(rng.integers(start, x + DIGIT))
        canvas[0, 0, y, start:end] = 1
    # What deslanting leaves of a slant.
    shear = rng.uniform(-0.15, 0.15)
    theta = torch.tensor([[[1, shear, 0], [0, 1, 0]]], dtype=torch.float32)
    grid = F.affine_grid(theta, list(canvas.shape), align_corners=False)
    canvas = F.grid_sample(canvas, grid, align_corners=False)[0, 0]

    # The band around the digits that uteg-v3's strip() cuts.
    height = bottom - top + 1
    band = canvas[
        max(0, round(top - STRIP_ABOVE * height)) : round(bottom + STRIP_BELOW * height) + 1
    ]
    columns = torch.nonzero(band.amax(0) > 0.3).flatten()
    if len(columns) == 0:
        return torch.zeros(1, HEIGHT, HEIGHT)
    cut = band[:, columns.min() : columns.max() + 1]
    width = max(1, round(cut.shape[1] * HEIGHT / cut.shape[0]))
    return resize(cut, HEIGHT, width).clamp(0, 1)[None]


class Synthetic(IterableDataset):
    """Each grade from one of the sets of digits, as one writer writes all of it."""

    def __init__(self, sources: list[list[np.ndarray]], weights: list[float], seed: int = 0):
        self.sources = sources
        self.weights = np.array(weights) / sum(weights)
        self.seed = seed

    def __iter__(self):
        worker = get_worker_info()
        rng = np.random.default_rng([self.seed, worker.id if worker else 0])
        while True:
            text = grade_text(rng)
            digits = self.sources[rng.choice(len(self.sources), p=self.weights)]
            yield draw(digits, text, rng), text
