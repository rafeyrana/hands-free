#!/usr/bin/env bash
# Post-train on reviewed local episodes produced in kinglet.multistep.record format.
set -euo pipefail
if [[ $# -eq 0 ]]; then echo 'Supply practice folders containing episodes.jsonl and contexts.jsonl.' >&2; exit 2; fi
source runtime.sh
BASE="$HANDS_FREE_DEPS/kinglet-training"
RUNS=${RUNS:-runs/pair}
GOAL=${GOAL:-runs/goals}
TRAIN=${TRAIN:-corpus/train}
TEST=${TEST:-corpus/test}
test -f "$RUNS/action/best/adapter_model.safetensors" || { echo 'Train a one-step pair first.' >&2; exit 2; }
python "$BASE/scripts/multistep_rows.py" --runs "$@" --out "$GOAL/data"
for file in rows dev_rows contexts; do
    test -s "$GOAL/data/$file.jsonl" || { echo "Missing $file. Collect more tasks with a separate development split." >&2; exit 2; }
done
python -c 'import torch; assert torch.cuda.is_available(), "This job requires CUDA"'
python -m kinglet.action.train --config "$BASE/configs/multistep.yaml" --device cuda --out "$GOAL/adapter" \
    --set "data.train=[$TRAIN]" --set "data.test=[$TEST]" --set "init_adapter=$RUNS/action/best" \
    --set "shortlist.spec=bienc@$RUNS/gate" --set "when.train_moments=$RUNS/examples/train.txt" \
    --set "when.dev_moments=$RUNS/examples/dev.txt" --set "goal.rows=$GOAL/data/rows.jsonl" \
    --set "goal.dev_rows=$GOAL/data/dev_rows.jsonl" --set "goal.contexts=$GOAL/data/contexts.jsonl"
