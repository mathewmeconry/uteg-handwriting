"""
Writes a trained reader as the JSON uteg-v3 loads: its convolutions in order, each weight and bias
as int8 bytes in base64 with one scale, like the digit model's. Weights keep PyTorch's layout,
(out, in, height, width) or (out, in, width).

    uv run export runs/reader.pt ../uteg-v3/app/lib/scan/readerModel.json
"""

import argparse
import base64
import json
from pathlib import Path

import torch
from torch import nn

from .model import Reader


def store(values: torch.Tensor) -> dict:
    scale = values.abs().max().item() / 127 or 1
    data = (values / scale).round().to(torch.int8).numpy().tobytes()
    return {"scale": scale, "data": base64.b64encode(data).decode()}


def stored_layers(model: Reader) -> list[dict]:
    return [
        {"shape": list(layer.weight.shape), "weights": store(layer.weight), "bias": store(layer.bias)}
        for layer in model.modules()
        if isinstance(layer, nn.Conv1d | nn.Conv2d)
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    model = Reader()
    model.load_state_dict(torch.load(args.model, map_location="cpu"))
    with torch.no_grad():
        args.out.write_text(json.dumps({"layers": stored_layers(model)}))
