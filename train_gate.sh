#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
source runtime.sh
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} MKL_NUM_THREADS=${MKL_NUM_THREADS:-2}
TRAIN=${TRAIN:-corpus/train}
TEST=${TEST:-corpus/test}
OUT=${OUT:-runs/gate}
mkdir -p "$OUT"
python - "$TRAIN" "$TEST" "$OUT" <<'PY'
from pathlib import Path
import json,sys,hashlib
import dataset as d
sets=[]
sha={}
for name,path in zip(['train','test'],sys.argv[1:3]):
    p=Path(path)
    ctx=d.S.load_contexts(p/'contexts.jsonl')
    cmds=d.S.load_commands(p/'commands.jsonl')
    assert len(cmds)>0, 'Empty split'
    d.audit(cmds,ctx)
    for f in ('contexts.jsonl','commands.jsonl'):
        sha[name+'/'+f]=hashlib.sha256((p/f).read_bytes()).hexdigest()
    sets.append({d.norm(c.utterance) for c in cmds})
if sets[0]&sets[1]:raise SystemExit('Train/test overlap! '+str(len(sets[0]&sets[1])))
out=Path(sys.argv[3])/'inputs.json'
if out.exists() and json.loads(out.read_text())!=sha:raise SystemExit('Data changed. Choose a new OUT.')
out.write_text(json.dumps(sha,indent=2))
PY
python -u -m kinglet.gate.run --device "${DEVICE:-cpu}" --config "$HANDS_FREE_DEPS/kinglet-training/configs/gate.yaml" \
 --out "$OUT" --max-steps "${STEPS:-180}" --set "encoder.name=${MINILM:-sentence-transformers/all-MiniLM-L6-v2}" \
 --set "encoder.revision=1110a243fdf4706b3f48f1d95db1a4f5529b4d41" \
 --set "data.train=[$TRAIN]" --set "data.test=[$TEST]" \
 --set train.eval_every=60 --set train.warmup_steps=12 --set train.contexts_per_batch=1 --set train.moments_per_context=16
