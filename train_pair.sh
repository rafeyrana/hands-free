#!/usr/bin/env bash
# Run from the project root via lab. Paths are relative to that root.
set -euo pipefail
source runtime.sh
BASE="$HANDS_FREE_DEPS/kinglet-training"
TRAIN=${TRAIN:-corpus/train}
TEST=${TEST:-corpus/test}
RUNS=${RUNS:-runs/pair}
GATE="$RUNS/gate"
ACTION="$RUNS/action"
EVAL="$RUNS/eval"
DEVICE=${DEVICE:-cuda}
D1=d1-2b
CONFIGS="$BASE/configs"
DEV_FRAC=0.1
K_LIST="16 32"
EXTRA=()
if [[ "${SMOKE:-0}" == 1 ]]; then
    DEVICE=cpu
    TRAIN="$BASE/examples/train"; TEST="$BASE/examples/test"
    D1=d1-tiny; CONFIGS="$BASE/configs/smoke"; DEV_FRAC=0.2; K_LIST="4 6"
    python -m kinglet.gate.run --config "$CONFIGS/gate.yaml" --device cpu --out "$GATE" \
        --set "data.train=[$TRAIN]" --set "data.test=[$TEST]"
else
    case "$DEVICE" in
        mps) python -c 'import torch; assert torch.backends.mps.is_available(), "Needs Apple Silicon and MPS"'
             EXTRA=(--set train.micro_batch=1 --set train.grad_accum=32 --set train.dev_batch=1 --set train.gradient_checkpointing=true)
             export PYTORCH_ENABLE_MPS_FALLBACK=1 ;;
        cuda) python -c 'import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "Use a BF16 CUDA GPU"';;
        *) echo "Set DEVICE to mps or cuda for the 2B model. Use bash lab smoke for CPU." >&2; exit 2;;
    esac
    # Gate can be prepared on CPU, then resumed with exactly the same settings.
    if [[ "${RECIPE:-pilot}" == checkpoint ]]; then
        python - "$TRAIN" "$TEST" "$GATE" "$RUNS/examples" <<'ENDPY'
from pathlib import Path
import sys,hashlib,json,shutil
train,test,gate,examples=map(Path,sys.argv[1:])
source=Path('checkpoints/massive-gate')
for kind,folder in [('train',train),('test',test)]:
    expected=json.loads((source/'inputs.json').read_text())
    for name in ('contexts.jsonl','commands.jsonl'):
        if hashlib.sha256((folder/name).read_bytes()).hexdigest()!=expected[kind+'/'+name]:
            raise SystemExit('Dataset differs. Use train-full with a new RUNS directory.')
    if (folder/'boundary_alternatives.jsonl').exists(): raise SystemExit('Additional labels found. Use train-full.')
for src,dst in [(source,gate),(Path('checkpoints/action-examples'),examples)]:
    if not dst.exists():shutil.copytree(src,dst)
    for f in src.rglob('*'):
        if f.is_file() and hashlib.sha256(f.read_bytes()).digest()!=hashlib.sha256((dst/f.relative_to(src)).read_bytes()).digest():
            raise SystemExit(f'{dst} differs from bundled files. Choose a fresh RUNS directory.')
ENDPY
    elif [[ "${RECIPE:-pilot}" == upstream ]]; then
        python -m kinglet.gate.run --config "$CONFIGS/gate.yaml" --out "$GATE" --device "$DEVICE" \
          --set encoder.revision=1110a243fdf4706b3f48f1d95db1a4f5529b4d41 --set "data.train=[$TRAIN]" --set "data.test=[$TEST]"
    else
        TRAIN="$TRAIN" TEST="$TEST" OUT="$GATE" DEVICE="${GATE_DEVICE:-cpu}" bash train_gate.sh
    fi
fi
if [[ "$D1" == d1-tiny || "${RECIPE:-pilot}" != checkpoint ]]; then
    python "$BASE/scripts/action_examples.py" --set "$TRAIN" --gate "$GATE" --dev-frac "$DEV_FRAC" --device "$DEVICE" --out "$RUNS/examples"
fi
python -m kinglet.action.train --config "$CONFIGS/action.yaml" --out "$ACTION" --device "$DEVICE" \
    --set "data.train=[$TRAIN]" --set "data.test=[$TEST]" --set "shortlist.spec=bienc@$GATE" \
    --set "when.train_moments=$RUNS/examples/train.txt" --set "when.dev_moments=$RUNS/examples/dev.txt" \
    ${EXTRA[@]+"${EXTRA[@]}"}
score_pair() {
    local ARGS=()
    if [[ -n "${5:-}" ]]; then ARGS=(--moments-file "$5"); fi
    python -m kinglet.evaluate --set "$1" --models "$D1@$ACTION" --prefilter "bienc@$GATE:$2" --query heard \
        --device "$DEVICE" --out "$3" --tag "$4" ${ARGS[@]+"${ARGS[@]}"}
}
rows=()
for k in $K_LIST; do
    score_pair "$TRAIN" "$k" "$EVAL/dev-k$k" dev "$RUNS/examples/dev-all.txt"
    rows+=("$k=$EVAL/dev-k$k/$D1-action-dev.decisions.jsonl")
done
python "$BASE/scripts/fit_thresholds.py" --set "$TRAIN" --gate-rows "$RUNS/examples/gate-dev.decisions.jsonl" \
  --action-rows "${rows[@]}" --dev-frac "$DEV_FRAC" --out "$RUNS/thresholds.json"
K=${K_LIST%% *}
python -m kinglet.evaluate --set "$TEST" --models "bienc@$GATE" --query heard --device "$DEVICE" --out "$EVAL/test" --tag test
score_pair "$TEST" "$K" "$EVAL/test" test
python -m kinglet.system --set "$TEST" --gate-rows "$EVAL/test/bienc-gate-test.decisions.jsonl" \
  --action-rows "$EVAL/test/$D1-action-test.decisions.jsonl" --settings "$RUNS/thresholds.json" --options "$K" --out "$EVAL/test/strict.json"
python -m kinglet.end_to_end --set "$TEST" --gate "$GATE" --action "$ACTION" --base "$D1" \
  --settings "$RUNS/thresholds.json" --options "$K" --device "$DEVICE" --out "$EVAL/test/end_to_end.json"
