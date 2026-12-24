"""Time single requests with a warm screen cache on the fixed evaluation set."""
import argparse
from itertools import cycle, islice
import json
import math
from pathlib import Path
import platform
from time import perf_counter_ns

import torch
import transformers

from bench import load_gate
from dataset import DATA, ROOT, S, audit
from fastcu.slots.model import load
from kinglet.gate.biencoder import BiEncoderPickerAdapter
from slots import samples


def summarize(ns):
    ordered = sorted(ns)
    if not ordered:
        raise ValueError("No samples")
    return {"n": len(ns), **{
        f"p{p}_ms": round(ordered[math.ceil(len(ns) * p / 100) - 1] / 1e6, 4)
        for p in (50, 95, 99)
    }}


def measure(predict, requests, expected, passes, warmup):
    if not requests or len(requests) != len(expected):
        raise ValueError("Mismatched request set and reference predictions")
    for request in islice(cycle(requests), warmup):
        predict(request)
    durations = []
    mismatches = 0
    for _ in range(passes):
        for request, reference in zip(requests, expected, strict=True):
            start = perf_counter_ns()
            result = predict(request)
            durations.append(perf_counter_ns() - start)
            mismatches += result != reference
    return dict(summarize(durations), passes=passes, reference_mismatches=mismatches)


def cpu_name():
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


@torch.inference_mode()
def run(args):
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    contexts = S.load_contexts(DATA / "test/contexts.jsonl")
    commands = S.load_commands(DATA / "test/commands.jsonl")
    audit(commands, contexts)
    picker = BiEncoderPickerAdapter(load_gate(ROOT / "checkpoints/massive-gate"), "cpu", "bienc")
    filler = load(str(ROOT / "checkpoints/slots"))
    picker.warm(contexts.values())
    keys = {key: list(ctx.by_id()) for key, ctx in contexts.items()}

    def gate(moment):
        scores = picker.score(moment)
        ranked = sorted(keys[moment.context.id], key=lambda key: -scores[key])[:16]
        return max(scores, key=scores.get), ranked[0]

    def slot(request):
        return filler.fill(*request)

    rows = json.loads((ROOT / "results/trained-gate.json").read_text())["rows"]
    predictions = {(r["id"], text): (winner, first)
                   for r in rows for text, winner, first, _ in r["trace"]}
    moments = [(c.id, m) for c in commands for m in S.expand(c, contexts)]
    rows = json.loads((ROOT / "results/trained-slots.json").read_text())["rows"]
    spans = {(r["id"], r["step"]): r["pred"] for r in rows}
    items = list(samples(commands, contexts))
    results = {
        "environment": dict(os=platform.system(), machine=platform.machine(), cpu=cpu_name(),
                            python=platform.python_version(), torch=torch.__version__,
                            transformers=transformers.__version__, threads=torch.get_num_threads(),
                            interop_threads=torch.get_num_interop_threads()),
        "batch_size": 1, "warmup_per_component": args.warmup, "screens": len(contexts),
        "method": "Sequential wall time, warm models and screens, nearest-rank percentiles",
        "gate_score_and_top16": measure(gate, [m for _, m in moments],
                                      [predictions[cid, m.pending] for cid, m in moments],
                                      args.gate_passes, args.warmup),
        "slot_fill_given_route": measure(slot, [(cand, text) for _, _, cand, text, _ in items],
                                        [spans[cid, i] for cid, i, *_ in items],
                                        args.slot_passes, args.warmup),
    }
    if picker.lazy_screens:
        raise RuntimeError("Unexpected uncached screen during benchmark")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results/local-latency.json")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--gate-passes", type=int, default=3)
    parser.add_argument("--slot-passes", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=32)
    args = parser.parse_args()
    if min(args.threads, args.gate_passes, args.slot_passes) < 1 or args.warmup < 0:
        parser.error("Use positive thread and pass counts and a nonnegative warmup")
    report = json.dumps(run(args), indent=2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report + "\n")
    print(report)
