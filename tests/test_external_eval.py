"""Protocol and recovery checks without model weights, accounts, or network."""
import json
import sys

import pytest

from jevany import external_eval
from jevany.external_eval import load_completed, run_requests
from jevany.suite import digest, read_json, write_json, write_jsonl
from scripts.build_external_eval import (
    PUBLIC_CONTEXT, SHORT_CONTEXT, build, jevbench_record, request_key, validate_file,
)
from scripts.replay_external_context import load_encoder, replay_entry
from scripts.report_external_eval import (
    collect_predictions, jevbench_reference, reference_reports, score_panel, typesafe_metrics, write_tables,
)


def task(kind="noul", expected="yes"):
    return {
        "id": "item", "family": "policy", "state": {"evidence": "A"},
        "question": {"type": kind, "instructions": "Choose",
                     **({"criteria": ["low", "high"]} if kind == "score" else {})},
        "labels": ["0", "1"] if kind == "score" else ["no", "yes"],
        "expected": expected, "split": "public", "provenance": {},
    }


@pytest.fixture
def external_suite(tmp_path):
    suite = tmp_path / "suite"
    suite.mkdir()
    queue = suite / "requests.jsonl"
    write_jsonl(queue, [
        {"key": key, "request": {
            "state": key, "questions": {"q": {"type": "noul", "instructions": "yes?"}},
        }, "context": PUBLIC_CONTEXT}
        for key in ("a", "b", "c")
    ])
    write_json(suite / "manifest.json", {
        "models": [{"id": "fixture", "backend": "jevany", "checkpoint": "unused"}],
        "requests": {"path": queue.name, "sha256": digest(queue)},
        "sources": {"revision": "original"},
    })
    return suite


@pytest.mark.parametrize("stage", ["loading", "inference"])
def test_cli_keeps_original_suite_provenance(external_suite, tmp_path, monkeypatch, stage):
    suite = external_suite
    manifest_path, queue = suite / "manifest.json", suite / "requests.jsonl"
    manifest = read_json(manifest_path)
    suite_hash, queue_hash = digest(manifest_path), digest(queue)
    runs = tmp_path / "runs"
    output = runs / "fixture" / "shard-0"
    calls = []

    def replace_suite():
        write_jsonl(queue, [{
            "key": "replacement", "request": {
                "state": "new input", "questions": {"q": {"type": "noul", "instructions": "yes?"}},
            }, "context": PUBLIC_CONTEXT,
        }])
        write_json(manifest_path, {
            **manifest, "requests": {"path": queue.name, "sha256": digest(queue)},
            "sources": {"revision": "replacement"},
        })

    class Predictor:
        provenance = {"backend": "fixture"}

        def __init__(self, *_args):
            if stage == "loading":
                replace_suite()

        def __call__(self, request, _context):
            calls.append(request["state"])
            if stage == "inference" and len(calls) == 1:
                replace_suite()
            return {"probabilities": {"q": {"false": .1, "true": .9}}}

    monkeypatch.setattr(external_eval, "DecisionPredictor", Predictor)
    monkeypatch.setattr(sys, "argv", [
        "external_eval", "--suite", str(suite), "--model", "fixture",
        "--out", str(output), "--device", "cpu",
    ])
    external_eval.main()

    metadata = read_json(output / "run.json")
    assert calls == ["a", "b", "c"]
    assert metadata["suite_manifest_sha256"] == suite_hash != digest(manifest_path)
    assert metadata["request_queue_sha256"] == queue_hash != digest(queue)
    assert metadata["sources"] == manifest["sources"]
    predictions, _ = collect_predictions(runs, manifest["models"][0], suite_hash)
    assert set(predictions) == {"a", "b", "c"}
    with pytest.raises(ValueError, match="wrong model or suite"):
        collect_predictions(runs, manifest["models"][0], digest(manifest_path))


@pytest.mark.parametrize("shard_index", [0, 1, 3])
def test_cli_resumes_unchanged_shards(external_suite, tmp_path, monkeypatch, shard_index):
    calls = []

    class Predictor:
        provenance = {"backend": "fixture"}

        def __init__(self, *_args):
            pass

        def __call__(self, request, _context):
            calls.append(request["state"])
            return {"probabilities": {"q": {"false": .1, "true": .9}}}

    output = tmp_path / "run"
    monkeypatch.setattr(external_eval, "DecisionPredictor", Predictor)
    monkeypatch.setattr(sys, "argv", [
        "external_eval", "--suite", str(external_suite), "--model", "fixture",
        "--out", str(output), "--device", "cpu",
        "--num-shards", "4", "--shard-index", str(shard_index),
    ])
    external_eval.main()
    saved = (output / "predictions.jsonl").read_bytes()
    external_eval.main()

    expected = ["a", "b", "c"][shard_index::4]
    assert calls == expected
    assert (output / "predictions.jsonl").read_bytes() == saved
    assert read_json(output / "completion.json") == {
        "complete": True, "requests": len(expected), "ok": len(expected), "rejected": 0,
    }
    metadata = read_json(output / "run.json")
    assert metadata["suite_manifest_sha256"] == digest(external_suite / "manifest.json")
    assert metadata["request_queue_sha256"] == digest(external_suite / "requests.jsonl")


def test_cli_rejects_changed_queue_before_loading(external_suite, tmp_path, monkeypatch):
    write_jsonl(external_suite / "requests.jsonl", [])

    def forbidden(*_args):
        pytest.fail("model was loaded before checking the inference queue")

    output = tmp_path / "run"
    monkeypatch.setattr(external_eval, "DecisionPredictor", forbidden)
    monkeypatch.setattr(sys, "argv", [
        "external_eval", "--suite", str(external_suite), "--model", "fixture",
        "--out", str(output), "--device", "cpu",
    ])
    with pytest.raises(ValueError, match="inference queue checksum mismatch"):
        external_eval.main()
    assert not output.exists()


def test_mapping_and_inference_identity_keep_gold_out():
    a, b = jevbench_record(task(expected="yes")), jevbench_record(task(expected="no"))
    assert a["questions"]["decision"]["label"] is True
    assert b["questions"]["decision"]["label"] is False
    assert request_key(a, PUBLIC_CONTEXT) == request_key(b, PUBLIC_CONTEXT)
    assert jevbench_record(task("score", 1))["questions"]["decision"]["label"] == 1
    with pytest.raises(ValueError, match="invalid JevBench noul"):
        jevbench_record(task(expected="true"))
    with pytest.raises(ValueError, match="integer"):
        jevbench_record(task("score", "1"))


def test_request_identity_preserves_option_order_and_context():
    a = {"state": "x", "questions": {"q": {
        "type": "choice", "criteria": {"a": "A", "b": "B"}, "label": "a"}}}
    b = {"state": "x", "questions": {"q": {
        "type": "choice", "criteria": {"b": "B", "a": "A"}, "label": "a"}}}
    assert request_key(a, PUBLIC_CONTEXT) != request_key(b, PUBLIC_CONTEXT)
    assert request_key(a, PUBLIC_CONTEXT) != request_key(a, {**PUBLIC_CONTEXT, "max_state": 4096})


def test_invalid_source_does_not_pass_freeze(tmp_path):
    path = tmp_path / "data.jsonl"
    path.write_text("{}\n")
    with pytest.raises(ValueError, match="checksum"):
        validate_file(path, {"sha256": "wrong", "records": 1})


def test_record_only_mmlu_uses_native_default_context(tmp_path):
    from jevany.suite import digest, write_json, write_jsonl

    sources = tmp_path / "sources"
    record = jevbench_record(task())
    for filename, manifest in (
        ("external/ekzhang-mmlupro-v1/records.jsonl", "external/ekzhang-mmlupro-v1/sample.json"),
        ("diagnostics/binding-v1.jsonl", "diagnostics/binding-v1.manifest.json"),
    ):
        path = sources / "kev/evals" / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        write_jsonl(path, [record])
        write_json(sources / "kev/evals" / manifest, {"sha256": digest(path), "records": 1})
    night = sources / "kev/evals/night2"
    night.mkdir()
    write_json(night / "manifest.json", {"files": {}})
    public = sources / "jevbench/datasets/public"
    public.mkdir(parents=True)
    splits = []
    for name in ("easy", "original", "hard"):
        path = public / f"{name}.jsonl"
        write_jsonl(path, [task()])
        splits.append({"name": name, "sha256": digest(path), "n": 1})
    write_json(public.parent / "manifest.json", {"splits": splits})
    suite = build({"models": [], "sources": {}}, sources, tmp_path / "suite")
    mmlu = next(panel for panel in suite["panels"] if "mmlupro" in panel["id"])
    assert mmlu["context"] == SHORT_CONTEXT
    assert all(panel["context"] == PUBLIC_CONTEXT for panel in suite["panels"]
               if panel["source"] == "jevbench")


def test_context_replay_requires_identical_encoding_and_order():
    request = {"state": "x", "questions": {"q": {
        "type": "choice", "criteria": {"a": "A", "b": "B"}}}}
    old = {"key": "old", "request": request, "context": PUBLIC_CONTEXT}
    new = {**old, "key": "new", "context": SHORT_CONTEXT}
    source = {"key": "old", "status": "ok", "wall_latency_ms": 4,
              "prediction": {"input_tokens": 2, "latency_ms": 3}}
    encoded = {"ids": [1, 2], "pos": [0, 1]}
    result = replay_entry(old, new, source, lambda *_: encoded)
    assert result["key"] == "new" and source["key"] == "old"
    assert result["prediction"] == source["prediction"]
    assert result["context_replay"]["result"] == "identical_full_encoding"
    with pytest.raises(ValueError, match="encodings differ"):
        replay_entry(old, new, source, lambda _, context: {
            **encoded, "pos": [0, int(context == PUBLIC_CONTEXT)]})
    permuted = {**request, "questions": {"q": {
        "type": "choice", "criteria": {"b": "B", "a": "A"}}}}
    with pytest.raises(ValueError, match="ordered API request"):
        replay_entry(old, {**new, "request": permuted}, source, lambda *_: encoded)
    with pytest.raises(ValueError, match="narrower"):
        replay_entry(new, old, source, lambda *_: encoded)


def test_context_replay_rejection_has_no_reused_prediction_or_latency():
    def overlong(*_):
        raise ValueError("state exceeds 384 tokens")

    old = {"key": "old", "request": {}, "context": PUBLIC_CONTEXT}
    new = {**old, "key": "new", "context": SHORT_CONTEXT}
    result = replay_entry(old, new, {"status": "ok", "wall_latency_ms": 4}, overlong)
    assert result["status"] == "rejected"
    assert "prediction" not in result and "wall_latency_ms" not in result


def test_replay_checks_pinned_head_when_recipe_has_no_weight_hash(tmp_path, monkeypatch):
    import shutil
    import torch

    model = {"id": "fixture", "backend": "jevany", "checkpoint": "owner/model@release-sha"}
    head = tmp_path / "fixture/head.pt"
    head.parent.mkdir()
    torch.save({"base": "fixture-base", "base_revision": "base-sha"}, head)
    published = tmp_path / "published.pt"
    shutil.copyfile(head, published)
    downloads = []

    def download(repository, filename, revision):
        downloads.append((repository, filename, revision))
        return published

    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
    monkeypatch.setattr("jevany.model.load_preprocessor", lambda *_, **__: object())
    weights = {"checkpoint": model["checkpoint"], "base": "fixture-base",
               "resolved_base_revision": "base-sha"}
    _, proof = load_encoder(model, tmp_path, weights)
    assert downloads == [("owner/model", "head.pt", "release-sha")]
    assert proof["base_revision"] == "base-sha"
    head.write_bytes(b"wrong metadata")
    with pytest.raises(ValueError, match="metadata checksum"):
        load_encoder(model, tmp_path, weights)


def test_resume_only_repairs_torn_final_line(tmp_path):
    path = tmp_path / "predictions.jsonl"
    good = json.dumps({"key": "a", "status": "ok"}) + "\n"
    path.write_text(good + '{"key":')
    assert set(load_completed(path, {"a", "b"})) == {"a"}
    assert path.read_text() == good
    path.write_text(good + good)
    with pytest.raises(ValueError, match="duplicate"):
        load_completed(path, {"a"})


def test_resume_and_rejection_keep_all_requests(tmp_path):
    request = {"state": "x", "questions": {"q": {"type": "noul", "instructions": "yes?"}}}
    requests = [{"key": "a", "request": request, "context": PUBLIC_CONTEXT},
                {"key": "b", "request": {**request, "state": "long"}, "context": PUBLIC_CONTEXT}]
    calls = []

    def predictor(req, context):
        assert "label" not in req["questions"]["q"]
        calls.append(req["state"])
        if req["state"] == "long":
            raise ValueError("state exceeds context")
        return {"probabilities": {"q": {"false": .1, "true": .9}}}

    result = run_requests(requests, predictor, tmp_path, {"model": "fixture"})
    assert result == {"complete": True, "requests": 2, "ok": 1, "rejected": 1}
    assert run_requests(requests, predictor, tmp_path, {"model": "fixture"}) == result
    assert len(calls) == 2
    with pytest.raises(ValueError, match="resume configuration"):
        run_requests(requests, predictor, tmp_path, {"model": "other"})


def test_rejected_and_missing_are_wrong_without_fake_probabilities():
    records = []
    for key in ("a", "b", "c"):
        record = jevbench_record({**task(), "id": key})
        record["_eval_key"] = key
        records.append(record)
    predictions = {
        "a": {"status": "ok", "prediction": {
            "probabilities": {"decision": {"false": .1, "true": .9}}}},
        "b": {"status": "rejected", "error": "context"},
    }
    scored, rows = score_panel(records, predictions)
    assert scored["all_requested_accuracy"] == pytest.approx(1 / 3)
    assert scored["answered_clean"]["acc"] == 1
    assert scored["answered_clean"]["n"] == len(rows) == 1
    assert not scored["complete"] and scored["missing_records"] == ["c"]


def test_unknown_evidence_is_not_scored_for_accuracy():
    record = jevbench_record(task())
    record["_meta"]["source"] = "night2_unknowable"
    record["_eval_key"] = "a"
    scored, _ = score_panel([record], {
        "a": {"status": "ok", "prediction": {
            "probabilities": {"decision": {"false": .1, "true": .9}}}},
    })
    assert scored["all_requested_accuracy"] is None
    assert scored["unknowable_confidence"]["fraction_p_max_ge_0_9"] == 1


def test_typesafe_weights_cases_equally_and_penalizes_missing(tmp_path):
    import csv

    records, rows = [], []
    for ident, group in (("a", "case1"), ("b", "case1"), ("c", "case2")):
        record = jevbench_record({**task(), "id": ident, "group": group})
        record["_meta"]["target"] = {"false": 0.0, "true": 1.0}
        record["_eval_key"] = ident
        records.append(record)
        if ident != "c":
            rows.append({"id": ident, "keys": ["false", "true"], "p": [0.0, 1.0]})
    result = typesafe_metrics(records, rows)
    assert result["evaluated"]["equal_case_modal_agreement"] == 1
    assert result["all_rows"]["equal_case_modal_agreement"] == .5
    assert result["all_rows"]["equal_case_total_variation"] == .5
    predictions = {ident: {"status": "ok", "prediction": {
        "probabilities": {"decision": {"false": 0.0, "true": 1.0}}}}
        for ident in ("a", "b")}
    predictions["c"] = {"status": "rejected", "error": "context"}
    panel, _ = score_panel(records, predictions)
    panel["typesafe"] = result
    assert panel["all_requested_accuracy"] == pytest.approx(2 / 3)
    write_tables({"panels": [{"id": "typesafe"}], "models": {
        "local": {"panels": {"typesafe": panel}}}}, tmp_path)
    with (tmp_path / "scores.csv").open() as stream:
        row = next(csv.DictReader(stream))
    assert row["accuracy"] == row["typesafe_all_rows_equal_case_tvd"] == "0.5"
    assert row["typesafe_answered_equal_case_agreement"] == "1.0"
    assert row["typesafe_answered_equal_case_tvd"] == "0.0"


def test_published_reference_alias_requires_identical_data_and_context(tmp_path):
    source = tmp_path / "kev/runs/jev-fixture"
    source.mkdir(parents=True)
    (source / "report.json").write_text(json.dumps({"suite_sha256": "manifest"}))
    panel = {"id": "kev/original/development", "upstream_manifest_sha256": "manifest",
             "upstream_sha256": "data", "context": PUBLIC_CONTEXT}
    alias = {**panel, "id": "kev/alias/development", "upstream_manifest_sha256": "other"}
    changed = {**alias, "id": "kev/changed/development", "upstream_sha256": "different"}
    reference = reference_reports(tmp_path, [panel, alias, changed])[0]
    assert reference["matching_panels"] == [panel["id"], alias["id"]]
    assert reference["provenance"] == "published_by_Kev_not_rerun"


def test_jevbench_reference_uses_only_exact_public_ids(tmp_path):
    source = tmp_path / "jevbench/results/v1.2"
    source.mkdir(parents=True)
    (source / "jevbench-v1.2-per-task.json").write_text(json.dumps({
        "systems": {"jev-1.13.0": {"display": "Jev 1.13.0", "public_tasks": {"item": ["c", .3]}}},
    }))
    records = {"jevbench/easy": [jevbench_record(task())]}
    reference = jevbench_reference(tmp_path, records)
    assert reference["panels"]["jevbench/easy"]["accuracy"] == 1
    assert "brier" not in reference["panels"]["jevbench/easy"]
    records["jevbench/easy"][0]["_meta"]["id"] = "unknown"
    with pytest.raises(ValueError, match="missing"):
        jevbench_reference(tmp_path, records)


def test_table_uses_native_metric_and_leaves_incomplete_accuracy_blank(tmp_path):
    import csv

    record = jevbench_record(task())
    record["_eval_key"] = "a"
    incomplete, _ = score_panel([record], {})
    native = {**incomplete, "complete": True, "missing_records": [],
              "jevbench": {"accuracy": .75}}
    result = {"panels": [{"id": "p"}], "models": {
        "missing": {"panels": {"p": incomplete}}, "native": {"panels": {"p": native}},
    }}
    write_tables(result, tmp_path)
    with (tmp_path / "scores.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert rows[0]["accuracy"] == ""
    assert rows[1]["accuracy"] == "0.75"
    assert rows[1]["metric"] == "JevBench native public accuracy"


def test_table_labels_published_baselines_and_does_not_invent_calibration(tmp_path):
    import csv

    record = jevbench_record(task())
    record["_eval_key"] = "a"
    incomplete, _ = score_panel([record], {})
    result = {
        "panels": [{"id": "jevbench/easy"}],
        "models": {"local": {"panels": {"jevbench/easy": incomplete}}},
        "official_jev_jevbench": {
            "provenance": "published_by_JevBench_not_rerun", "source_path": "source.json",
            "panels": {"jevbench/easy": {"questions": 48, "accuracy": 1.0}},
        },
    }
    write_tables(result, tmp_path)
    with (tmp_path / "scores.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert rows[1]["measurement"] == "published_by_JevBench_not_rerun"
    assert rows[1]["answered_brier"] == rows[1]["model_latency_median_ms"] == ""
    with (tmp_path / "accuracy.csv").open() as stream:
        matrix = list(csv.reader(stream))
    assert matrix[-1] == ["jev-1.13.0-published-by-jevbench", "1.0"]


def test_published_rejection_uses_the_same_accuracy_denominator(tmp_path):
    import csv

    records = [jevbench_record({**task(), "id": ident}) for ident in ("a", "b")]
    for record in records:
        record["_eval_key"] = record["_meta"]["id"]
    incomplete, _ = score_panel(records, {})
    result = {
        "panels": [{"id": "p"}], "models": {"local": {"panels": {"p": incomplete}}},
        "official_jev": [{
            "report": {"clean": {"n": 1, "acc": 1.0},
                       "coverage": {"requested_records": 2, "evaluated_records": 1, "rejected_records": 1}},
            "matching_panels": ["p"], "provenance": "published_by_Kev_not_rerun",
            "source_path": "reference.json",
        }],
    }
    write_tables(result, tmp_path)
    with (tmp_path / "scores.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert rows[1]["accuracy"] == "0.5"
