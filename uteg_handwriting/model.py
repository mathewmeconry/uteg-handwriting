"""
Reads a whole cell at once instead of digit by digit: convolutions turn the strip into a column of
features every 4 pixels, and each column tells which symbol it sees, or none (CTC). Only layers that
are easy to write again in TypeScript: convolutions, ReLU and max pooling.
"""

import torch
from torch import nn

HEIGHT = 32
"""Height of a strip; its width follows the writing."""
STEP = 4
"""Pixels of the strip per output column."""

SYMBOLS = "0123456789."
"""What the model reads. A comma is read as the point. Class 0 is CTC's blank."""
CLASSES = len(SYMBOLS) + 1


class Reader(nn.Module):
    def __init__(self, channels=(16, 32, 64, 64), hidden=96):
        super().__init__()
        c1, c2, c3, c4 = channels
        self.convolutions = nn.Sequential(
            nn.Conv2d(1, c1, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 16 × W/2
            nn.Conv2d(c1, c2, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 8 × W/4
            nn.Conv2d(c2, c3, 3, padding=1), nn.ReLU(), nn.MaxPool2d((2, 1)),  # 4 × W/4
            nn.Conv2d(c3, c4, 3, padding=1), nn.ReLU(), nn.MaxPool2d((2, 1)),  # 2 × W/4
            # The two rows left become one: a column of features.
            nn.Conv2d(c4, hidden, (2, 1)), nn.ReLU(),
        )
        # Along the strip, each column looks at its neighbours, to see a digit as a whole.
        self.columns = nn.Sequential(
            nn.Conv1d(hidden, hidden, 3, padding=1), nn.ReLU(),
            nn.Conv1d(hidden, hidden, 3, padding=1), nn.ReLU(),
            nn.Conv1d(hidden, CLASSES, 1),
        )

    def forward(self, strips: torch.Tensor) -> torch.Tensor:
        """Strips (batch, 1, HEIGHT, width) to log probabilities (width / STEP, batch, CLASSES)."""
        features = self.convolutions(strips).squeeze(2)
        return self.columns(features).permute(2, 0, 1).log_softmax(2)


def encode(text: str) -> list[int]:
    return [SYMBOLS.index(symbol) + 1 for symbol in text]


def greedy(log_probs: torch.Tensor) -> list[str]:
    """The most likely symbol of each column, repeats and blanks dropped."""
    texts = []
    for best in log_probs.argmax(2).T.tolist():
        symbols = [b for i, b in enumerate(best) if b != 0 and (i == 0 or best[i - 1] != b)]
        texts.append("".join(SYMBOLS[s - 1] for s in symbols))
    return texts
