#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ -e outputs/final_test/selection.json ]]; then
    echo 'Final selection already exists; do not restart the entire schedule.' >&2
    exit 1
fi
for checkpoint in 209oqocx aw20bflz; do
    test -s "checkpoints/$checkpoint.pt"
done
test -s outputs/llm/0a8qe7jy.jsonl
test -s studies/hpo.sqlite3
for run in 209oqocx aw20bflz 0a8qe7jy; do
    test -s wandb/run-*-"$run"/files/wandb-summary.json
done

# Keep Strata off during training to release GPU memory.
if curl -fsS --max-time 5 http://127.0.0.1:8080/v1/models >/dev/null 2>&1; then
    bash scripts/stop_strata.sh
fi

# If a training attempt fails, preserve the deadline by falling back to the
# baseline (or another completed full-data run), not a subset checkpoint.
date
uv run python -m src.hpo --full --top-k 1 || echo 'WARNING: Random full-data training failed' >&2
date
uv run python -m src.hpo --pretrained --full --top-k 1 || echo 'WARNING: Pretrained full-data training failed' >&2

# Freeze all choices before any test split is loaded.
uv run python -m src.final_eval select
uv run python -m src.final_eval random
uv run python -m src.final_eval pretrained

# The longest final evaluation runs last, on the same pinned server.
date
bash scripts/setup_strata.sh
trap 'bash scripts/stop_strata.sh' EXIT
uv run python -m src.llm --prompt prompts/reasoning.txt --effort off --split test
date
