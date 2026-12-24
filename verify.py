"""Rebuild the split in memory and replay the archived CPU models offline."""
from collections import defaultdict
from itertools import combinations
import json

from bench import gate_scores, load_gate, score_gate
from dataset import DATA, ROOT, S, audit, norm
from fastcu.slots.model import load
from infer import check_files, verify_weights
from kinglet.gate.data import _tokset, split
from slots import evaluate, samples

CHECKPOINTS = ROOT / "checkpoints"
GATE = CHECKPOINTS / "massive-gate"


def require(value, message):
    if not value:
        raise ValueError(message)


def check_partitions(parts):
    for name, cmds in parts.items():
        require(cmds and len(cmds) == len({c.id for c in cmds}), f"Invalid IDs in {name}")
        require(len(cmds) == len({norm(c.utterance) for c in cmds}), f"Repeated text in {name}")
    for a, b in combinations(parts, 2):
        for key in (lambda c: c.id, lambda c: norm(c.utterance)):
            overlap = set(map(key, parts[a])) & set(map(key, parts[b]))
            require(not overlap, f"{len(overlap)} overlaps between {a} and {b}")


def check_data():
    check_files(DATA, json.loads((GATE / "inputs.json").read_text()))
    ctx = S.load_contexts(DATA / "train/contexts.jsonl")
    pool = S.load_commands(DATA / "train/commands.jsonl")
    test_ctx = S.load_contexts(DATA / "test/contexts.jsonl")
    test = S.load_commands(DATA / "test/commands.jsonl")
    audit(pool, ctx)
    audit(test, test_ctx)
    train, dev, _ = split(pool, ctx, 0.1, 13)
    check_partitions({"train": train, "dev": dev, "test": test})
    split_ids = json.loads((GATE / "split.json").read_text())
    for key, cmds in (("train", train), ("dev", dev)):
        require([c.id for c in cmds] == split_ids[key + "_commands"], f"{key} commands changed")
        valid = {m.id for c in cmds for m in S.expand(c, ctx)}
        require(len(valid) == split_ids[f"n_{key}_moments"], f"{key} prefix count changed")
        for name, count in ([("train", 3121)] if key == "train" else [("dev", 264), ("dev-all", len(valid))]):
            file = CHECKPOINTS / "action-examples" / (name + ".txt")
            ids = [x for x in file.read_text().splitlines() if x and not x.startswith("#")]
            require(len(ids) == len(set(ids)) == count and set(ids) <= valid,
                    f"Invalid action examples in {name}")
    return pool, test, test_ctx


def check_predictions(pool, test, ctx):
    expected = json.loads((ROOT / "results/trained-gate.json").read_text())
    gold = {r["id"]: r for r in expected["rows"]}
    require(expected["complete"] and len(gold) == len(test) == len(expected["rows"]),
            "Incomplete gate reference")
    model = load_gate(GATE)
    queries = defaultdict(list)
    for c in test:
        for m in S.expand(c, ctx):
            queries[m.context.id].append(m.pending)
    scores = {k: gate_scores(model, ctx[k], texts) for k, texts in queries.items()}
    sets = [_tokset(c.utterance) for c in pool]
    changed = []
    for c in test:
        row = score_gate(c, ctx, scores, sets)
        ref = gold[c.id]
        # Compare discrete results. Last-place logit noise can vary across CPU kernels.
        if (any(row[k] != ref[k] for k in row if k != "trace")
                or [x[:3] for x in row["trace"]] != [x[:3] for x in ref["trace"]]):
            changed.append(c.id)
    require(not changed, f"Gate predictions changed on {len(changed)} cases, first IDs {changed[:5]}")
    filler = load(str(CHECKPOINTS / "slots"))
    got = evaluate(filler, samples(test, ctx))
    ref = json.loads((ROOT / "results/trained-slots.json").read_text())
    require(got["rows"] == ref["rows"], "Span predictions differ from the reference")
    print(f"Matched {len(test)} commands, {sum(map(len, queries.values()))} prefixes "
          f"and {got['n']} known-route slot predictions.")


if __name__ == "__main__":
    verify_weights()
    check_predictions(*check_data())
