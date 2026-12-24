#!/usr/bin/env bash
# Research reconstruction. Run in the speech dependency’s separate Python environment.
set -euo pipefail
cd "$(dirname "$0")"
source runtime.sh
cd "$HANDS_FREE_DEPS/earlybird"
BASE=${MOONSHINE:-UsefulSensors/moonshine-streaming-tiny}
RUN=${ASR_RUN:-runs/rebuild}
PY=${ASR_PYTHON:-.venv/bin/python}
if [[ ! -x "$PY" ]]; then echo 'Set up the separate Earlybird environment first. See TECHNICAL.md.' >&2; exit 2; fi
manifest=()
for dir in ls_clean_100 ls_clean_360 ls_other_500 ps_clean kokoro_train; do
  path="data/$dir/manifest.jsonl"
  if [[ ! -s "$path" ]]; then echo "Prepare $path first." >&2; exit 2; fi
  manifest+=("$path")
done
"$PY" -c 'import torch; assert torch.cuda.is_available(), "This training recipe requires CUDA"'
mkdir -p "$RUN"
if [[ ! -f "$RUN/vocabulary/tied_in/kept_ids.json" ]]; then
  "$PY" scripts/prune_vocab.py "$BASE" "$RUN/vocabulary" "${manifest[@]}"
fi
real=(--data data/ls_clean_100:1 --data data/ls_clean_360:3 --data data/ls_other_500:3 --data data/ps_clean:3)
base=(--model "$BASE" --teacher "$BASE" --batch 48 --workers 2 --device cuda --enc-kd 1 --end-p 0.3 --batch-secs 20 --save-every 1000)
prefix=("${base[@]}" "${real[@]}" --data data/kokoro_train:1 --ghost 2 --ghost-weight 0.3 --ghost-end --kd-agree --min-heard 0.05 --lead 0.3)
"$PY" scripts/train.py "$RUN/cuts" "${base[@]}" "${real[@]}" --init "$RUN/vocabulary/tied_in" \
  --lr 5e-5 --warmup 500 --steps 10000 --ghost 0 --lead 0.06
"$PY" scripts/train.py "$RUN/prefix" "${prefix[@]}" --init "$RUN/cuts/step10000" \
  --lr 5e-5 --warmup 500 --steps 20000
"$PY" scripts/train.py "$RUN/pad" "${prefix[@]}" --init "$RUN/prefix/step20000" \
  --lr 2e-5 --warmup 200 --steps 5000 --pad
"$PY" scripts/train.py "$RUN/qat" "${prefix[@]}" --init "$RUN/pad/step5000" \
  --lr 2e-5 --warmup 200 --steps 5000 --pad --qat 4
"$PY" scripts/pack.py pack "$RUN/qat/step5000" "$RUN/packed" --bits 4 --keep 'encoder\.embedder' --keep-bits 8
"$PY" scripts/trim_tokenizer.py "$RUN/packed" "$RUN/export"
"$PY" scripts/trim_tokenizer.py --check "$RUN/packed" "$RUN/export"
cp release/earlybird/earlybird.py "$RUN/export/"
echo "Evaluate with bash lab speech --model $HANDS_FREE_DEPS/earlybird/$RUN/export from the project root."
