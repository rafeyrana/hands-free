from io import StringIO
import json
from types import SimpleNamespace

import pytest

from infer import check_files, parse_request, serve
from verify import check_data, check_partitions


def test_release_inputs_and_selections():
    _, test, _ = check_data()
    assert len(test) == 205


def test_reject_duplicate_and_cross_split_labels():
    base = SimpleNamespace(id="a", utterance="Open notes.")
    for invalid in (SimpleNamespace(id="b", utterance="open   NOTES"),
                    SimpleNamespace(id="a", utterance="open mail")):
        with pytest.raises(ValueError, match="overlap"):
            check_partitions({"dev": [base], "test": [invalid]})
        with pytest.raises(ValueError):
            check_partitions({"train": [base, invalid]})


def test_inference_protocol():
    model = SimpleNamespace(predict=lambda screen, text: {"winner": "@not_yet"})
    sample = '{"id":"ok","text":"  open  notes ","screen":"finder"}'
    assert parse_request(sample) == ("ok", "finder", "open notes")
    out = StringIO()
    assert serve(model, ["{}", sample], out) == 1
    error, result = map(json.loads, out.getvalue().splitlines())
    assert "error" in error and "winner" not in error
    assert result["id"] == "ok" and result["winner"] == "@not_yet"
    assert result["preview_only"] is True and result["schema"] == 1


@pytest.mark.parametrize("line", ["not json", "null", "[]" * 5000,
                                  '{"id": 1, "text":"open", "screen":"finder"}',
                                  '{"id":"a","text":" ", "screen":"finder"}',
                                  '{"id":"a","text":"go","screen":"finder","execute":true}'])
def test_reject_invalid_input(line):
    with pytest.raises(ValueError):
        parse_request(line)


def test_release_digests(tmp_path):
    path = tmp_path / "tensor"
    for present in (False, True):
        if present:
            path.write_bytes(b"unexpected content")
        with pytest.raises(ValueError, match="Missing or changed"):
            check_files(tmp_path, {"tensor": "0" * 64})
