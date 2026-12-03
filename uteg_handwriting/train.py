"""
Trains the reader on drawn grades, and on real strips when given, then reads the held-out writers.

    uv run train --mnist data/mnist --eval data/strips/js2 data/strips/mk [options]

Real strips only say which grade is written, not how: `8.50` may be written `8,5`. Each is learnt
as any of the ways it may be written (ways_written), whichever the model finds most likely.
"""

import argparse
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .european import load_european
from .model import STEP, Reader, encode, greedy
from .strips import load_folder, thousandths, ways_written
from .synth import Synthetic, load_digits, load_mnist


def pad(strips: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """The strips as one batch, padded on the right, and how many columns of each are read."""
    width = math.ceil(max(4 * STEP, *(s.shape[2] for s in strips)) / STEP) * STEP
    batch = torch.zeros(len(strips), *strips[0].shape[:2], width)
    for index, strip in enumerate(strips):
        batch[index, :, :, : strip.shape[2]] = strip
    lengths = torch.tensor([math.ceil(s.shape[2] / STEP) for s in strips])
    return batch, lengths


def collate(samples):
    strips, texts = zip(*samples)
    return *pad(list(strips)), list(texts)


def ctc(log_probs, lengths, texts, reduction):
    targets = torch.tensor([symbol for text in texts for symbol in encode(text)])
    target_lengths = torch.tensor([len(text) for text in texts])
    # A strip too narrow for its text has no alignment: its loss is infinite and would ruin the
    # weights, so it counts as 0.
    return F.ctc_loss(
        log_probs, targets, lengths, target_lengths, reduction=reduction, zero_infinity=True
    )


def real_loss(log_probs, lengths, grades):
    """Of each strip, the loss of the way of writing its grade the model finds most likely."""
    # Only ways the strip is wide enough for: one column per symbol, and a blank between repeats.
    # An impossible one makes the gradient nan, even when its loss is left out afterwards.
    def fits(way: str, columns: int) -> bool:
        return len(way) + sum(a == b for a, b in zip(way, way[1:])) <= columns

    ways = [
        [way for way in ways_written(grade) if fits(way, int(length))]
        for grade, length in zip(grades, lengths)
    ]
    if not any(ways):
        return log_probs.new_zeros(())
    owner = torch.tensor([i for i, w in enumerate(ways) for _ in w], device=log_probs.device)
    flat = [way for w in ways for way in w]
    losses = ctc(log_probs[:, owner], lengths[owner.cpu()], flat, "none")
    best = torch.full((len(grades),), -math.inf, device=log_probs.device)
    best = best.scatter_reduce(0, owner, -losses, "amax")
    # logsumexp per strip, steadied by its best way.
    total = torch.zeros_like(best).scatter_add(0, owner, (-losses - best[owner]).exp())
    has_way = torch.tensor([len(w) > 0 for w in ways], device=log_probs.device)
    return -(best + total.log())[has_way].mean()


@torch.no_grad()
def evaluate(model, folders: dict[str, list], device) -> tuple[int, str]:
    """How many strips are read right, and a line saying it per folder."""
    model.eval()
    lines, right_all, count_all = [], 0, 0
    for name, samples in folders.items():
        right = 0
        for start in range(0, len(samples), 128):
            chunk = samples[start : start + 128]
            batch, _ = pad([strip for strip, _ in chunk])
            texts = greedy(model(batch.to(device)).cpu())
            for text, (_, grade) in zip(texts, chunk):
                right += thousandths(text) == round(float(grade) * 1000)
        lines.append(f"{name} {right}/{len(samples)}")
        right_all += right
        count_all += len(samples)
    model.train()
    return right_all, f"{right_all}/{count_all} right ({', '.join(lines)})"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mnist", type=Path, required=True)
    parser.add_argument("--european", type=Path, help="digits from prepare-european")
    parser.add_argument("--train-real", type=Path, nargs="*", default=[])
    parser.add_argument(
        "--own-digits", action="store_true", help="also draw grades from the --train-real digits"
    )
    parser.add_argument("--eval", type=Path, nargs="*", default=[])
    parser.add_argument("--from", dest="start", type=Path)
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0, help="runs with other seeds show the noise")
    parser.add_argument("--out", type=Path, default=Path("runs/reader.pt"))
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    model = Reader().to(device)
    if args.start:
        model.load_state_dict(torch.load(args.start, map_location=device))
    parameters = sum(p.numel() for p in model.parameters())
    print(f"{parameters} parameters on {device}")

    held_out = {folder.name: load_folder(folder) for folder in args.eval}
    real = [sample for folder in args.train_real for sample in load_folder(folder)]
    sources, weights = [load_mnist(args.mnist)], [1.0]
    if args.european:
        # Judges write 1 and 7 the European way, which MNIST barely has.
        sources.append(load_european(args.european))
        weights.append(2.0)
    if args.own_digits:
        # New grades in the judges' own hand, not only the ~1300 they wrote. Only from the
        # training writers, so the held-out ones stay unseen.
        sources.append(load_digits(args.train_real))
        weights.append(2.0)
    drawn = DataLoader(
        Synthetic(sources, weights, args.seed),
        batch_size=args.batch,
        num_workers=args.workers,
        collate_fn=collate,
    )
    optimiser = torch.optim.Adam(model.parameters(), lr=args.lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, args.steps)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    started = time.time()
    best_right = -1
    for step, (batch, lengths, texts) in enumerate(drawn, 1):
        loss = ctc(model(batch.to(device)), lengths, texts, "mean")
        if real:
            chosen = torch.randint(len(real), (args.batch,)).tolist()
            real_batch, real_lengths = pad([real[i][0] for i in chosen])
            log_probs = model(real_batch.to(device))
            loss = loss + real_loss(log_probs, real_lengths, [real[i][1] for i in chosen])
        optimiser.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
        optimiser.step()
        schedule.step()
        if step % 500 == 0 or step == args.steps:
            line = f"step {step} loss {loss.item():.3f} {time.time() - started:.0f}s"
            if not held_out:
                torch.save(model.state_dict(), args.out)
            elif step % 2000 == 0 or step == args.steps:
                right, summary = evaluate(model, held_out, device)
                line += " " + summary
                # The model that reads the held-out writers best is kept.
                if right > best_right:
                    best_right = right
                    torch.save(model.state_dict(), args.out)
                    line += " (kept)"
            print(line, flush=True)
        if step == args.steps:
            break


if __name__ == "__main__":
    main()
