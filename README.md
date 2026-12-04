# uteg-handwriting

Trains the model that reads handwritten grades on [UTEG](https://github.com/mathewmeconry/uteg-v3)
judging sheets. It reads a whole cell at once (a small convolutional network with CTC) instead of
cutting it into digits first, so digits that touch or a comma that looks like a digit no longer
depend on where a cut falls.

Training runs here in PyTorch. The app runs the model itself in TypeScript, with weights exported
from here.

## Data

Everything in `data/` stays out of the repository: it is judges' handwriting.

- `data/mnist/`: the four MNIST `.gz` files. Grades are drawn from their digits.
- `data/european.npz`: European handwritten digits (a 1 with an upstroke, a 7 with a bar), from
  the CC0 Kaggle dataset of photos with one folder per digit:
  `uv run prepare-european <dataset folder>`. Passed with `--european`, two of three drawn
  grades use them.
- `data/cells/<writer>/`: labelled cells, `<name>.pgm` and `labels.csv` (`name,grade`), from
  `pnpm export:handwriting` in uteg-v3 or cut from scanned test sheets.
- `data/strips/<writer>/`: what the model reads, made from the cells by uteg-v3, so the app and
  the training cut them the same way:

```bash
pnpm --dir ../uteg-v3 export:strips $PWD/data/strips $PWD/data/cells/*
```

It also prints how many cells the app's current reader reads right, and writes
each writer's single digits to `data/strips/<writer>/digits/` where a cell could be cut into as
many pieces as its grade has digits.

## Training

```bash
uv run train --mnist data/mnist --eval data/strips/js2 data/strips/mk --out runs/reader.pt
```

- `--train-real <folders>`: also learn from real strips. Hold writers out with `--eval`, never
  single cells, or a writer's style is learnt and the numbers look better than they are.
- `--own-digits`: also draw grades from the digits of the `--train-real` writers, so they are
  seen in new grades and not only in the ones they wrote.
- `--from <file>`: go on training a model.
- `--steps`, `--batch`, `--lr`, `--workers`.

It uses the GPU when PyTorch finds one (an NVIDIA driver is needed), otherwise the CPU.

## Into the app

```bash
uv run export runs/reader.pt ../uteg-v3/app/lib/scan/readerModel.json
```

Writes the weights as int8 with a scale per array, which reads the same as the floats.

## Comparing setups

```bash
./round.sh <plain|european|own|both> <seed>...
```

Trains the setup three times per seed, each time holding out another group of writers, and prints
how well each run read its held-out writers. Seeds differ by up to 80 of 738 cells, so compare
setups over several seeds. `WORKERS` sets the loader processes per run (default 4).
