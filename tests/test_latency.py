import pytest

from latency import measure, summarize


def test_percentile_nearest_rank():
    times = [n * 1_000_000 for n in range(20, 0, -1)]
    assert summarize(times) == {"n": 20, "p50_ms": 10, "p95_ms": 19, "p99_ms": 20}
    with pytest.raises(ValueError):
        summarize([])


def test_measure_excludes_warmup_and_counts_disagreement():
    calls = []

    def predict(value):
        calls.append(value)
        return value

    report = measure(predict, ["a", "b"], ["a", "c"], passes=2, warmup=3)
    assert calls == ["a", "b", "a", "a", "b", "a", "b"]
    assert report["n"] == 4
    assert report["reference_mismatches"] == 2
    with pytest.raises(ValueError):
        measure(predict, ["a"], [], passes=1, warmup=1)
