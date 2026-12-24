"""Line-oriented local inference for the two experimental checkpoints. No executor."""
import argparse
from contextlib import redirect_stdout
import json
import math
import os
from pathlib import Path
import sys

import torch

from bench import load_gate
from cases import contexts
from dataset import DATA, ROOT, S
from fastcu.slots.model import load
from integration.restore import digest
from kinglet.gate.biencoder import BiEncoderPickerAdapter
from kinglet.loaded import _Probe


def check_files(root, manifest):
    for name, expected in manifest.items():
        path = root / name
        if not path.is_file() or digest(path) != expected:
            raise ValueError(f"Missing or changed file {name}")


def verify_weights():
    try:
        check_files(ROOT, json.loads((ROOT / "checkpoints/weights.json").read_text()))
        check_files(ROOT, json.loads((ROOT / "checkpoints/metadata.json").read_text()))
    except ValueError as exc:
        raise SystemExit(f"{exc}. Check the release version and run bash lab restore.") from exc
    if os.environ.get("MINILM"):
        raise SystemExit("Unset MINILM to use the verified release.")


class Preview:
    def __init__(self, screens):
        verify_weights()
        self.screens = screens
        model = load_gate(ROOT / "checkpoints/massive-gate")
        self.limit = model.cfg["encoder"]["max_query_tokens"]
        self.picker = BiEncoderPickerAdapter(model, "cpu", "bienc")
        self.filler = load(str(ROOT / "checkpoints/slots"))

    @torch.inference_mode()
    def predict(self, screen, text):
        if screen not in self.screens:
            raise ValueError("Unknown screen")
        ctx = self.screens[screen]
        if not ctx.candidates:
            raise ValueError("No candidates on screen")
        tokens = self.picker.model.encoder.tokenizer(text, truncation=False)["input_ids"]
        if len(tokens) > self.limit:
            raise ValueError(f"Input exceeds {self.limit} tokens including special tokens")
        scores = self.picker.score(_Probe(ctx, text))
        if not all(math.isfinite(x) for x in scores.values()):
            raise RuntimeError("Nonfinite gate scores")
        candidates = ctx.by_id()
        top = sorted(candidates, key=lambda k: -scores[k])[:16]
        winner = max(scores, key=scores.get)
        candidate = candidates.get(winner)
        arguments = self.filler.fill(candidate, text) if candidate and candidate.slots else {}
        return {"winner": winner, "wait_gap": round(scores[S.NOT_YET] - scores[top[0]], 6),
                "top16": top, "tier": candidate.tier if candidate else None, "slots": arguments}


def parse_request(line):
    if len(line) > 8192:
        raise ValueError("Request too long")
    try:
        obj = json.loads(line)
    except (ValueError, RecursionError):
        raise ValueError("Invalid JSON") from None
    fields = {"id", "screen", "text"}
    if (not isinstance(obj, dict) or set(obj) != fields
            or any(not isinstance(v, str) or not v.strip() for v in obj.values())):
        raise ValueError("Expected id, screen and text as nonempty strings")
    if len(obj["id"]) > 128 or len(obj["screen"]) > 256:
        raise ValueError("Identifier too long")
    try:
        obj["text"].encode("utf-8")
    except UnicodeError:
        raise ValueError("Invalid Unicode in text") from None
    return obj["id"], obj["screen"], " ".join(obj["text"].split())


def serve(model, source, target):
    errors = 0
    for line in source:
        result = {"schema": 1, "model": "hands-free-v0.1.0", "preview_only": True, "id": None}
        try:
            key, screen, text = parse_request(line)
            result["id"] = key
            result.update(model.predict(screen, text))
        except ValueError as exc:
            errors += 1
            result["error"] = str(exc)
        print(json.dumps(result, allow_nan=False), file=target, flush=True)
    return int(errors > 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA / "test")
    args = parser.parse_args()
    output = sys.stdout
    with redirect_stdout(sys.stderr):
        model = Preview(contexts(args.data))
        return serve(model, sys.stdin, output)


if __name__ == "__main__":
    raise SystemExit(main())
