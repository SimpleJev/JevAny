"""Shard merging preserves the results of evaluating the whole population."""
import json
import math
import sys
from pathlib import Path

import pytest

from jevany.benchmark import evaluate_records
from jevany.suite import digest, read_json, write_json, write_jsonl
from scripts import eval_multimodal, merge_eval_shards


class Predictor:
    temperature = 1.0
    base_loading = {"canonical_base": "fixture"}

    def __init__(self, run, *_args):
        self.run = Path(run)

    def __call__(self, record):
        return {
            "probabilities": {"q": {"a": 0.75, "b": 0.25}},
            "logits": {"q": {"a": math.log(0.75), "b": math.log(0.25)}},
            "inference_temperature": self.temperature,
            "latency_ms": record["state"]["index"] + 1,
        }


def make_shards(tmp_path, monkeypatch, count=2, indices=(0, 1, 2)):
    records = [
        {
            "state": {"index": index},
            "media": [],
            "questions": {"q": {
                "type": "choice", "criteria": {"a": "A", "b": "B"},
                "label": "a" if index % 2 else "b", "src": "fixture_choice",
            }},
            "_meta": {
                "id": f"row-{index:03d}", "source": "fixture",
                "group_id": f"row-{index:03d}", "variant": "clean",
            },
        }
        for index in range(count)
    ]
    suite = tmp_path / "suite"
    suite.mkdir()
    split = suite / "development.jsonl"
    write_jsonl(split, records)
    write_json(suite / "manifest.json", {
        "files": {split.name: {"sha256": digest(split), "records": len(records)}},
    })
    run = tmp_path / "checkpoint"
    run.mkdir()
    root = tmp_path / "shards"
    monkeypatch.setattr(eval_multimodal, "LocalPredictor", Predictor)
    for directory_index, shard_index in enumerate(indices):
        monkeypatch.setattr(sys, "argv", [
            "eval_multimodal.py", "--run", str(run), "--suite", str(suite),
            "--out", str(root / f"shard-{directory_index:03d}"), "--device", "cpu",
            "--num-shards", str(len(indices)), "--shard-index", str(shard_index),
        ])
        eval_multimodal.main()
    return root, records, run


def merge(root, output, monkeypatch):
    monkeypatch.setattr(sys, "argv", [
        "merge_eval_shards.py", "--root", str(root), "--out", str(output),
    ])
    merge_eval_shards.main()


@pytest.mark.parametrize("count,indices", [
    pytest.param(5, (0, 1), id="uneven-nonempty-shards"),
    pytest.param(2, (0, 1, 2), id="empty-last-shard"),
    pytest.param(2, (2, 1, 0), id="empty-first-shard"),
    pytest.param(0, (0, 1), id="all-empty-shards"),
])
def test_merge_matches_unsharded_evaluation(tmp_path, monkeypatch, capsys, count, indices):
    root, records, run = make_shards(tmp_path, monkeypatch, count, indices)
    expected, rows = evaluate_records(records, Predictor(run), tmp_path / "unsharded")
    output = tmp_path / "merged"

    merge(root, output, monkeypatch)

    report = read_json(output / "report.json")
    assert {key: report[key] for key in expected} == expected
    assert report["shards"] == len(indices)
    assert read_json(output / "rows.json") == rows
    assert (output / "predictions.jsonl").read_text() == (
        tmp_path / "unsharded" / "predictions.jsonl"
    ).read_text()
    assert json.loads(capsys.readouterr().out) == {
        "records": count, "questions": count, "clean": expected["clean"],
    }


@pytest.mark.parametrize("field,value", [
    ("mode", "blank"),
    ("checkpoint", {"requested": "different-model"}),
    ("calibration", {
        "inference_temperature": 2.0, "additional_temperature": 1.0,
        "logits_recorded": False,
    }),
    ("calibration", {
        "inference_temperature": 1.0, "additional_temperature": 2.0,
        "logits_recorded": False,
    }),
])
def test_merge_rejects_conflicting_provenance_even_on_empty_shards(
    tmp_path, monkeypatch, field, value,
):
    root, _, _ = make_shards(tmp_path, monkeypatch)
    path = root / "shard-002" / "report.json"
    report = read_json(path)
    assert report["coverage"]["evaluated_questions"] == 0
    report[field] = value
    write_json(path, report)
    output = tmp_path / "merged"

    with pytest.raises(ValueError, match=f"shard provenance differs for {field}"):
        merge(root, output, monkeypatch)

    assert not output.exists()


def test_merge_still_requires_all_shards_to_finish(tmp_path, monkeypatch):
    root, _, _ = make_shards(tmp_path, monkeypatch)
    path = root / "shard-002" / "report.json"
    path.rename(path.with_name("unfinished.json"))
    output = tmp_path / "merged"

    with pytest.raises(ValueError, match="incomplete shard set"):
        merge(root, output, monkeypatch)

    assert not output.exists()
