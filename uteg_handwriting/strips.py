"""
Real strips as uteg-v3 exports them: a folder of `<name>.pgm`, ink white on black, HEIGHT rows,
and `labels.csv` with lines `name,grade`. One folder is one writer, where that is known.
"""

import re
from pathlib import Path

import numpy as np
import torch

from .model import HEIGHT


def read_pgm(path: Path) -> np.ndarray:
    data = path.read_bytes()
    header = re.match(rb"P5\s+(\d+)\s+(\d+)\s+255\s", data)
    if not header:
        raise ValueError(f"{path} is no 8-bit PGM")
    width, height = int(header[1]), int(header[2])
    return np.frombuffer(data, np.uint8, width * height, header.end()).reshape(height, width)


def load_folder(folder: Path) -> list[tuple[torch.Tensor, str]]:
    """The folder's strips as (1, HEIGHT, width) tensors with ink 1, and their grade."""
    samples = []
    for line in (folder / "labels.csv").read_text().splitlines():
        name, grade = line.strip().split(",")
        image = read_pgm(folder / f"{name}.pgm")
        if image.shape[0] != HEIGHT:
            raise ValueError(f"{folder / name}.pgm is {image.shape[0]} rows high, not {HEIGHT}")
        samples.append((torch.from_numpy(image.astype(np.float32) / 255)[None], grade))
    return samples


def ways_written(grade: str) -> list[str]:
    """
    How a judge may have written a grade the labels give as `8.50`: `8.50`, `8.5`, `850` or `85`.
    The labels say what the grade is, not how it was written.
    """
    whole, _, decimals = grade.partition(".")
    shortest = len(decimals.rstrip("0"))
    ways = [whole] if shortest == 0 else []
    for length in range(max(shortest, 1), len(decimals) + 1):
        ways += [f"{whole}.{decimals[:length]}", f"{whole}{decimals[:length]}"]
    return ways


def thousandths(text: str) -> int | None:
    """What a reading means as a grade, as the decoder of uteg-v3 takes it, or None."""
    if text.count(".") > 1 or not text.replace(".", ""):
        return None
    if "." in text:
        whole, decimals = text.split(".")
    elif text.startswith("10") and set(text[2:]) <= {"0"}:
        whole, decimals = "10", text[2:]
    else:
        whole, decimals = text[:1], text[1:]
    if not whole or len(whole) > 2 or len(decimals) > 3 or int(whole) > 10:
        return None
    value = int(whole) * 1000 + int((decimals + "000")[:3])
    return value if value <= 10000 else None
