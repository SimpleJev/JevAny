"""Exercise the frozen JevBench entry points without model weights or GPUs."""
import sys

import pytest

from jevany.suite import digest, read_json, write_json, write_jsonl
from scripts import evaluate_jevbench, evaluate_letter_readout


@pytest.fixture
def jevbench_suite(tmp_path, monkeypatch):
    suite = tmp_path / "suite"
    suite.mkdir()
    records = [
        {
            "state": f"{tier} evidence {index}",
            "questions": {"q": {
                "type": "choice", "instructions": "Choose", "src": "fixture",
                "criteria": {"a": "A", "b": "B"}, "label": "a",
            }},
            "_meta": {
                "id": f"{tier}-{index}", "group_id": f"{tier}-{index}",
                "source": "fixture", "variant": "clean",
            },
        }
        for tier, count in (("easy", 48), ("original", 72), ("hard", 111))
        for index in range(count)
    ]
    split = suite / "development.jsonl"
    write_jsonl(split, records)
    manifest = {
        "name": evaluate_jevbench.EXPECTED_SUITE,
        "source_files": {"source.json": "original-source"},
        "files": {split.name: {"sha256": digest(split), "records": len(records)}},
    }
    write_json(suite / "manifest.json", manifest)
    monkeypatch.setattr(evaluate_jevbench, "EXPECTED_DEVELOPMENT_SHA256", digest(split))
    return suite, records, manifest


@pytest.fixture(params=["native", "letter", "letter-sample"])
def evaluator(request, jevbench_suite, tmp_path, monkeypatch):
    suite, _, _ = jevbench_suite
    output = tmp_path / "evaluation"
    args = ["evaluate", "--base", "unused", "--suite", str(suite), "--out", str(output)]
    if request.param == "native":
        module, predictor = evaluate_jevbench, "LocalPredictor"
        args += ["--run", "unused"]
    else:
        module, predictor = evaluate_letter_readout, "LetterReadoutPredictor"
        args += ["--device", "cpu"]
        if request.param == "letter-sample":
            args += ["--sample-per-tier", "1"]
    monkeypatch.setattr(sys, "argv", args)
    return module, predictor, output, request.param == "letter-sample"


@pytest.mark.parametrize("change", [
    "unchanged", "replace-loading", "replace-inference", "remove-loading", "remove-inference",
])
def test_reports_keep_verified_suite_provenance(jevbench_suite, evaluator, monkeypatch, change):
    suite, records, manifest = jevbench_suite
    module, predictor_name, output, sampled = evaluator
    split = suite / "development.jsonl"
    calls = []

    def change_suite(stage):
        if change == f"replace-{stage}":
            write_jsonl(split, [])
            write_json(suite / "manifest.json", {
                **manifest,
                "source_files": {"source.json": "replacement-source"},
                "files": {split.name: {"sha256": digest(split), "records": 0}},
            })
        elif change == f"remove-{stage}":
            split.unlink()
            (suite / "manifest.json").unlink()

    class Predictor:
        provenance = {"backend": "fixture"}
        base_loading = {"canonical_base": "unused"}

        def __init__(self, *_args, **_kwargs):
            change_suite("loading")

        def __call__(self, record):
            if not calls:
                change_suite("inference")
            calls.append(record)
            return {"probabilities": {"q": {"a": 0.75, "b": 0.25}}, "latency_ms": 1.0}

    monkeypatch.setattr(module, predictor_name, Predictor)
    module.main()

    expected = [row for row in records if row["_meta"]["id"].endswith("-0")] if sampled else records
    assert calls == expected
    report = read_json(output / "report.json")
    assert report["suite_sha256"] == manifest["files"]["development.jsonl"]["sha256"]
    assert report["suite"] == manifest["name"]
    assert report["source_sha256"] == manifest["source_files"]
    assert report["coverage"]["evaluated_records"] == len(expected)
    assert report["clean"]["n"] == len(expected)
    assert report["tiers"] == {
        tier: {"questions": count, "correct": count, "accuracy": 1.0}
        for tier, count in (
            (("easy", 1), ("original", 1), ("hard", 1)) if sampled
            else (("easy", 48), ("original", 72), ("hard", 111))
        )
    }
    if change.startswith("replace-"):
        assert report["suite_sha256"] != digest(split)
    if module is evaluate_letter_readout:
        assert report["sample_per_tier"] == int(sampled)
        assert report["readout"] == Predictor.provenance
        assert report["base_loading"] == Predictor.base_loading


@pytest.mark.parametrize("corruption", ["manifest", "split"])
def test_corrupt_suite_fails_before_model_loading(jevbench_suite, evaluator, monkeypatch, corruption):
    suite, _, manifest = jevbench_suite
    module, predictor_name, output, _ = evaluator
    if corruption == "manifest":
        manifest["files"]["development.jsonl"]["sha256"] = "0" * 64
        write_json(suite / "manifest.json", manifest)
        error = "unexpected JevBench development manifest hash"
    else:
        write_jsonl(suite / "development.jsonl", [])
        error = "suite checksum mismatch"

    def forbidden(*_args, **_kwargs):
        pytest.fail("invalid suite reached model loading")

    monkeypatch.setattr(module, predictor_name, forbidden)
    with pytest.raises(ValueError, match=error):
        module.main()
    assert not output.exists()
