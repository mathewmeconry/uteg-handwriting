#!/usr/bin/env bash
# Trains one setup on each of the three writer groups, holding that group out, for each seed given.
# The groups of one seed run at the same time. At the end it prints the best reading of each run.
#
#   ./round.sh <plain|european|own|both> <seed>...
#
# Logs and models go to runs/<setup>-<group>-s<seed>.{log,pt}. WORKERS (default 4) sets the
# loader processes per run.
set -euo pipefail
cd "$(dirname "$0")"

setup=${1:?usage: ./round.sh <plain|european|own|both> <seed>...}
shift
[ $# -gt 0 ] || { echo "give at least one seed" >&2; exit 1; }
case $setup in
  plain) flags=() ;;
  european) flags=(--european data/european.npz) ;;
  own) flags=(--own-digits) ;;
  both) flags=(--european data/european.npz --own-digits) ;;
  *) echo "unknown setup $setup" >&2; exit 1 ;;
esac

declare -A groups=(
  [a]="js2 mirjam andy jasi"
  [b]="mk js1 mariano simone"
  [c]="paper ipad suess eckert mathias thoeme"
)
writers=$(ls data/strips)
mkdir -p runs

for seed in "$@"; do
  for group in a b c; do
    held_out=() train=()
    for writer in $writers; do
      if [[ " ${groups[$group]} " == *" $writer "* ]]; then
        held_out+=("data/strips/$writer")
      else
        train+=("data/strips/$writer")
      fi
    done
    name=runs/$setup-$group-s$seed
    uv run train --mnist data/mnist "${flags[@]}" --seed "$seed" --workers "${WORKERS:-4}" \
      --train-real "${train[@]}" --eval "${held_out[@]}" --out "$name.pt" >"$name.log" 2>&1 &
  done
  wait
done

for seed in "$@"; do
  for group in a b c; do
    name=runs/$setup-$group-s$seed
    best=$(grep '(kept)' "$name.log" | tail -1 || true)
    echo "$name: ${best:-no evaluation, see $name.log}"
  done
done
