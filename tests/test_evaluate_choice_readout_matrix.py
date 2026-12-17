import json
import math
import sys
from copy import deepcopy
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from jevany.suite import digest, read_json, write_json, write_jsonl
from scripts import evaluate_choice_readout_matrix as matrix
from scripts.evaluate_choice_readout_matrix import (
    _attach_soft_gold,
    _typed_record,
    _typed_soft_metrics,
    evaluate,
    reuse_completed,
)

INFERENCE = {"backend": "fixture"}


def test_typed_record_uses_ordered_argmax_when_soft_gold_is_tied():
    row = {
        "id": "tie-case",
        "split": "test",
        "workflow": "unit",
        "state": json.dumps({"context": "A tied teacher distribution"}),
        "questions": json.dumps({
            "decision": {
                "type": "choice",
                "criteria": {"first": "First option", "second": "Second option"},
            }
        }),
        # The convenience label intentionally disagrees with the benchmark's
        # ordered argmax rule and must not determine the converted target.
        "gold": json.dumps({
            "decision": {
                "label": "second",
                "probabilities": {"first": 0.5, "second": 0.5},
            }
        }),
    }

    record = _typed_record(row)

    assert record["questions"]["decision"]["label"] == "first"
    assert record["questions"]["decision"]["target"] == {
        "first": 0.5,
        "second": 0.5,
    }


def test_typed_soft_metrics_normalize_distributions_and_use_hard_labels():
    rows = [
        {"p": [8.0, 2.0], "gold": [3.0, 1.0], "label": 0},
        {"p": [4.0, 6.0], "gold": [1.0, 1.0], "label": 0},
    ]

    result = _typed_soft_metrics(rows, bins=2)

    expected_kl = (
        0.75 * math.log(0.75 / 0.8)
        + 0.25 * math.log(0.25 / 0.2)
        + 0.5 * math.log(0.5 / 0.4)
        + 0.5 * math.log(0.5 / 0.6)
    ) / 2
    assert result["n"] == 2
    assert result["correct"] == 1
    assert result["accuracy"] == pytest.approx(0.5)
    assert result["kl_from_gold"] == pytest.approx(expected_kl)
    assert result["brier"] == pytest.approx(0.0125)
    assert result["ece"] == pytest.approx(0.2)
    assert result["mean_confidence"] == pytest.approx(0.7)


def test_attach_soft_gold_aligns_values_to_each_prediction_rows_key_order():
    record = {
        "questions": {
            "choice": {"target": {"alpha": 0.1, "beta": 0.9}},
            "score": {"target": {"0": 0.2, "1": 0.3, "2": 0.5}},
        }
    }
    rows = [
        {"question": "choice", "keys": ["beta", "alpha"]},
        {"question": "score", "keys": ["2", "0", "1"]},
    ]

    _attach_soft_gold(rows, record)

    assert rows[0]["gold"] == [0.9, 0.1]
    assert rows[1]["gold"] == [0.5, 0.2, 0.3]


def test_evaluate_base_only_result_saves_choice_component(tmp_path):
    record = {
        "state": "Choose the right option.",
        "questions": {
            "decision": {
                "type": "choice",
                "criteria": {"wrong": "Wrong", "right": "Right"},
                "label": "right",
                "target": {"right": 0.8, "wrong": 0.2},
                "src": "unit/base-only",
            }
        },
        "_meta": {
            "id": "base-only",
            "group_id": "base-only",
            "source": "unit",
            "variant": "clean",
        },
    }

    def predictor(_record):
        return {
            # Reverse insertion order relative to criteria to exercise keyed
            # probability alignment in the full evaluation path.
            "probabilities": {"decision": {"right": 0.9, "wrong": 0.1}},
            "latency_ms": 2.0,
            "input_tokens": 12,
        }

    destination = tmp_path / "base"
    report = evaluate("typed_test", [record], predictor, destination, inference=INFERENCE)

    assert set(report["components"]) == {"choice"}
    assert report["components"]["choice"]["clean"]["acc"] == pytest.approx(1.0)
    assert not (destination / "native-rows.json").exists()
    rows = json.loads((destination / "choice-rows.json").read_text())
    assert rows[0]["keys"] == ["wrong", "right"]
    assert rows[0]["p"] == pytest.approx([0.1, 0.9])
    assert rows[0]["gold"] == pytest.approx([0.2, 0.8])
    prediction = json.loads(
        (destination / "predictions.jsonl").read_text().strip()
    )
    assert set(prediction["component_probabilities"]) == {"choice"}


def test_evaluate_rejects_empty_dataset_without_creating_output(tmp_path):
    destination = tmp_path / "empty"

    def forbidden(_record):
        pytest.fail("empty dataset reached inference")

    with pytest.raises(ValueError, match="typed_test: evaluation dataset is empty"):
        evaluate("typed_test", [], forbidden, destination, inference=INFERENCE)

    assert not destination.exists()


def test_reuse_completed_validates_report_and_component_rows(tmp_path):
    destination = tmp_path / "typed_test"
    record = {
        "state": "state",
        "questions": {"q": {
            "type": "choice", "criteria": {"a": None, "b": None},
            "label": "a", "target": {"a": .75, "b": .25}, "src": "unit/reuse",
        }},
        "_meta": {
            "id": "reuse", "group_id": "reuse", "source": "unit", "variant": "clean",
        },
    }

    def predictor(_record):
        return {
            "probabilities": {"q": {"a": .75, "b": .25}},
            "latency_ms": 1.0,
            "input_tokens": 4,
            "efficient_long_context_attention_used": False,
        }

    expected = evaluate("typed_test", [record], predictor, destination, inference=INFERENCE)
    owner = type("Predictor", (), {"return_components": False})()

    assert reuse_completed(
        "typed_test", [record], destination, return_components=owner.return_components,
    ) == expected

    (destination / "choice-rows.json").unlink()
    with pytest.raises(RuntimeError, match="missing or incomplete"):
        reuse_completed("typed_test", [record], destination, return_components=owner.return_components)


@pytest.fixture(params=[False, True], ids=["base", "checkpoint"])
def completed_dataset(request, tmp_path):
    records = [{
        "state": f"Evidence {index}",
        "questions": {
            "q": {"type": "choice", "criteria": {"a": "A", "b": "B"},
                  "label": "a", "target": {"a": 0.75, "b": 0.25}, "src": "fixture"},
            "done": {"type": "noul", "label": True,
                     "target": {"false": 0.25, "true": 0.75}, "src": "fixture"},
        },
        "_meta": {"id": f"fixture/{index}", "group_id": str(index),
                  "source": "fixture", "variant": "clean"},
    } for index in range(2)]
    owner = SimpleNamespace(return_components=request.param)

    def predictor(_record):
        probabilities = {"q": {"a": 0.75, "b": 0.25}, "done": {"false": 0.25, "true": 0.75}}
        result = {"probabilities": probabilities, "latency_ms": 1.0, "input_tokens": 4}
        if owner.return_components:
            result["component_probabilities"] = {"choice": probabilities, "native": probabilities}
        return result

    destination = tmp_path / "typed_test"
    report = evaluate("typed_test", records, predictor, destination, inference=INFERENCE)
    return records, owner, destination, report


def test_reuse_accepts_identical_inputs_loaded_again(completed_dataset):
    records, owner, destination, report = completed_dataset
    reloaded = json.loads(json.dumps(records))
    assert reuse_completed(
        "typed_test", reloaded, destination, return_components=owner.return_components,
    ) == report


@pytest.mark.parametrize("change", [
    "state", "instructions", "label", "soft-target", "record-id", "source",
    "record-order", "question-order", "option-order",
])
def test_reuse_rejects_changed_inputs_with_unchanged_counts(completed_dataset, change):
    records, owner, destination, report = completed_dataset
    changed = deepcopy(records)
    question = changed[0]["questions"]["q"]
    if change == "state":
        changed[0]["state"] = "Different evidence"
    elif change == "instructions":
        question["instructions"] = "Use the updated policy"
    elif change == "label":
        question["label"] = "b"
    elif change == "soft-target":
        question["target"] = {"a": 0.6, "b": 0.4}
    elif change == "record-id":
        changed[0]["_meta"]["id"] = "replacement"
    elif change == "source":
        changed[0]["_meta"]["source"] = "replacement"
    elif change == "record-order":
        changed.reverse()
    elif change == "question-order":
        changed[0]["questions"] = dict(reversed(changed[0]["questions"].items()))
    elif change == "option-order":
        question["criteria"] = dict(reversed(question["criteria"].items()))

    with pytest.raises(RuntimeError, match="input fingerprint"):
        reuse_completed("typed_test", changed, destination, return_components=owner.return_components)
    assert read_json(destination / "report.json") == report


def test_reuse_rejects_legacy_reports_without_input_fingerprint(completed_dataset):
    records, owner, destination, report = completed_dataset
    report.pop("records_sha256", None)
    write_json(destination / "report.json", report)
    with pytest.raises(RuntimeError, match="no input fingerprint.*new output directory"):
        reuse_completed("typed_test", records, destination, return_components=owner.return_components)


@pytest.fixture
def matrix_inputs(tmp_path):
    def record(identifier, modality="text"):
        return {
            "state": f"Evidence for {identifier}",
            "questions": {"q": {
                "type": "choice", "criteria": {"a": "A", "b": "B"},
                "label": "a", "src": "fixture",
            }},
            "_meta": {
                "id": identifier, "group_id": identifier, "source": "fixture",
                "variant": "clean", "modality": modality,
            },
        }

    paths = {name: tmp_path / name for name in ("jevbench", "transfer", "typed", "jevjudge")}
    suites = {
        "jevbench": {"development": [record("jevbench")]},
        "transfer": {
            "development": [record("transfer-dev")],
            "test": [record("transfer-test")],
        },
        "jevjudge": {"test": [record("judge-text"), record("judge-image", "image")]},
    }
    for name, splits in suites.items():
        paths[name].mkdir()
        files = {}
        for split, records in splits.items():
            path = paths[name] / f"{split}.jsonl"
            write_jsonl(path, records)
            files[path.name] = {"sha256": digest(path), "records": len(records)}
        write_json(paths[name] / "manifest.json", {"name": name, "files": files})

    (paths["typed"] / "all").mkdir(parents=True)
    typed = record("typed")
    pq.write_table(pa.Table.from_pylist([{
        "id": "typed", "split": "test", "workflow": "fixture",
        "state": json.dumps(typed["state"]),
        "questions": json.dumps(typed["questions"]),
        "gold": json.dumps({"q": {"probabilities": {"a": 0.75, "b": 0.25}}}),
    }]), paths["typed"] / "all" / "test-00000-of-00001.parquet")
    typed_manifest = paths["typed"] / ".hf-fetch.json"
    write_json(typed_manifest, {"resolved_revision": "original-revision"})
    files = {
        "jevbench_development_sha256": paths["jevbench"] / "development.jsonl",
        "jevbench_manifest_sha256": paths["jevbench"] / "manifest.json",
        "transfer_manifest_sha256": paths["transfer"] / "manifest.json",
        "transfer_development_sha256": paths["transfer"] / "development.jsonl",
        "transfer_test_sha256": paths["transfer"] / "test.jsonl",
        "typed_test_sha256": paths["typed"] / "all" / "test-00000-of-00001.parquet",
        "jevjudge_test_sha256": paths["jevjudge"] / "test.jsonl",
        "jevjudge_manifest_sha256": paths["jevjudge"] / "manifest.json",
    }
    expected = {key: digest(path) for key, path in files.items()}
    expected["typed_revision"] = "original-revision"
    return paths, files, typed_manifest, expected


@pytest.fixture(params=["base", "checkpoint"])
def matrix_cli(request, matrix_inputs, tmp_path, monkeypatch):
    paths, _, _, _ = matrix_inputs
    output = tmp_path / "matrix"
    args = [
        "evaluate_choice_readout_matrix", f"--{request.param}", "unused",
        "--base-load-path", "unused", "--model-name", "fixture",
        "--device", "cpu", "--dtype", "fp32", "--out", str(output),
    ]
    for name, path in paths.items():
        args.extend([f"--{name}", str(path)])
    if request.param == "checkpoint":
        args.extend([
            "--expected-jevbench-native-correct", "1",
            "--expected-transfer-native-correct", "1",
        ])
    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setattr(matrix, "_code_revision", lambda: "fixture-code")
    return output, request.param


@pytest.mark.parametrize("change", [
    "unchanged", "replace-loading", "remove-loading", "replace-inference", "remove-inference",
])
def test_matrix_keeps_loaded_dataset_provenance(matrix_inputs, matrix_cli, monkeypatch, change):
    _, files, typed_manifest, expected = matrix_inputs
    output, source = matrix_cli
    calls = []

    def change_inputs(stage):
        if change == f"replace-{stage}":
            for path in files.values():
                path.write_text("replaced after loading\n")
            write_json(typed_manifest, {"resolved_revision": "replacement-revision"})
        elif change == f"remove-{stage}":
            for path in [*files.values(), typed_manifest]:
                path.unlink()

    class Predictor:
        checkpoint = None
        base_loading = {"canonical_base": "unused"}
        provenance = {"backend": "fixture"}

        def __init__(self, **kwargs):
            self.return_components = kwargs["return_components"]
            change_inputs("loading")

        def __call__(self, record):
            identifier = record["_meta"]["id"]
            calls.append(identifier)
            if identifier == "judge-text":
                change_inputs("inference")
            probabilities = {"q": {"a": 0.75, "b": 0.25}}
            result = {"probabilities": probabilities, "latency_ms": 1.0, "input_tokens": 4}
            if self.return_components:
                result["component_probabilities"] = {
                    "choice": probabilities, "native": probabilities,
                }
            return result

    monkeypatch.setattr(matrix, "LetterReadoutPredictor", Predictor)
    matrix.main()

    manifest = read_json(output / "manifest.json")
    assert manifest["datasets"] == expected
    assert calls == ["jevbench", "transfer-dev", "transfer-test", "typed", "judge-text"]
    components = {"choice", "native"} if source == "checkpoint" else {"choice"}
    assert set(manifest["reports"]) == {
        "jevbench_public", "transfer_calibration", "transfer_test", "typed_test", "jevjudge_text",
    }
    for report in manifest["reports"].values():
        assert report["records"] == report["questions"] == 1
        assert set(report["components"]) == components
        for component in report["components"].values():
            assert component["clean"]["acc"] == 1.0
    if change.startswith("replace-"):
        assert all(manifest["datasets"][key] != digest(path) for key, path in files.items())
    elif change.startswith("remove-"):
        assert all(not path.exists() for path in [*files.values(), typed_manifest])
    else:
        calls.clear()
        monkeypatch.setattr(sys, "argv", [
            *sys.argv, "--resume", "--preexisting-code-revision", "fixture-code",
        ])
        matrix.main()
        resumed = read_json(output / "manifest.json")
        assert not calls
        assert resumed["datasets"] == expected
        assert resumed["reports"] == manifest["reports"]
        assert set(resumed["protocol"]["resume"]["reused_datasets"]) == set(manifest["reports"])


@pytest.mark.parametrize("suite,split", [
    ("jevbench", "development"), ("transfer", "test"), ("jevjudge", "test"),
])
def test_matrix_rejects_corrupt_suite_before_model_loading(
    matrix_inputs, matrix_cli, monkeypatch, suite, split,
):
    paths, _, _, _ = matrix_inputs
    write_jsonl(paths[suite] / f"{split}.jsonl", [])

    def forbidden(**_kwargs):
        pytest.fail("invalid suite reached model loading")

    monkeypatch.setattr(matrix, "LetterReadoutPredictor", forbidden)
    with pytest.raises(ValueError, match="suite checksum mismatch"):
        matrix.main()


@pytest.mark.parametrize("matrix_cli", ["checkpoint"], indirect=True)
@pytest.mark.parametrize("dataset,identifier,expected_calls", [
    ("jevbench_public", "jevbench", ["jevbench"]),
    ("transfer_calibration", "transfer-dev", ["jevbench", "transfer-dev"]),
])
def test_matrix_checks_native_parity_before_next_dataset(
    matrix_cli, monkeypatch, dataset, identifier, expected_calls,
):
    output, _ = matrix_cli
    calls = []

    class Predictor:
        checkpoint = None
        base_loading = {"canonical_base": "unused"}
        provenance = {"backend": "fixture"}

        def __init__(self, **_kwargs):
            pass

        def __call__(self, record):
            calls.append(record["_meta"]["id"])
            native = {"a": 0.25, "b": 0.75} if record["_meta"]["id"] == identifier else {
                "a": 0.75, "b": 0.25,
            }
            return {
                "component_probabilities": {
                    "choice": {"q": {"a": 0.75, "b": 0.25}},
                    "native": {"q": native},
                },
                "latency_ms": 1.0,
                "input_tokens": 4,
            }

    monkeypatch.setattr(matrix, "LetterReadoutPredictor", Predictor)
    with pytest.raises(RuntimeError, match=f"{dataset} native parity failed: expected 1, got 0"):
        matrix.main()
    assert calls == expected_calls
    assert read_json(output / dataset / "report.json")["components"]["native"]["clean"]["acc"] == 0
    expected_directories = {"jevbench_public"}
    if dataset == "transfer_calibration":
        expected_directories.add("transfer_calibration")
    assert {path.name for path in output.iterdir()} == expected_directories
    assert not (output / "manifest.json").exists()


def test_matrix_resume_rejects_changed_labels_without_replacing_results(
    matrix_inputs, matrix_cli, monkeypatch,
):
    paths, _, _, _ = matrix_inputs
    output, _ = matrix_cli
    calls = []

    class Predictor:
        checkpoint = None
        base_loading = {"canonical_base": "unused"}
        provenance = {"backend": "fixture"}

        def __init__(self, **kwargs):
            self.return_components = kwargs["return_components"]

        def __call__(self, record):
            calls.append(record["_meta"]["id"])
            probabilities = {"q": {"a": 0.75, "b": 0.25}}
            result = {"probabilities": probabilities, "latency_ms": 1.0, "input_tokens": 4}
            if self.return_components:
                result["component_probabilities"] = {"choice": probabilities, "native": probabilities}
            return result

    monkeypatch.setattr(matrix, "LetterReadoutPredictor", Predictor)
    matrix.main()
    original = {path.relative_to(output): path.read_bytes() for path in output.rglob("*") if path.is_file()}
    data_path = paths["jevbench"] / "development.jsonl"
    records = [json.loads(line) for line in data_path.read_text().splitlines()]
    records[0]["questions"]["q"]["label"] = "b"
    write_jsonl(data_path, records)
    manifest_path = paths["jevbench"] / "manifest.json"
    manifest = read_json(manifest_path)
    manifest["files"][data_path.name]["sha256"] = digest(data_path)
    write_json(manifest_path, manifest)
    calls.clear()
    monkeypatch.setattr(sys, "argv", [
        *sys.argv, "--resume", "--preexisting-code-revision", "fixture-code",
    ])

    def forbidden(**_kwargs):
        pytest.fail("changed resume inputs reached model loading")

    monkeypatch.setattr(matrix, "LetterReadoutPredictor", forbidden)
    with pytest.raises(RuntimeError, match="input fingerprint"):
        matrix.main()
    assert not calls
    assert {path.relative_to(output): path.read_bytes() for path in output.rglob("*") if path.is_file()} == original


@pytest.fixture
def matrix_predictor(matrix_cli, tmp_path, monkeypatch):
    _, source = matrix_cli
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    for filename in ("adapter_model.safetensors", "head.pt", "adapter_config.json"):
        (checkpoint / filename).write_bytes(b"original checkpoint fixture")
    calls = []

    class Predictor:
        base_loading = {"canonical_base": "unused", "override_config_sha256": "original"}
        provenance = {"backend": "fixture", "chat_template_sha256": "original"}
        fail_on = None

        def __init__(self, **kwargs):
            self.return_components = kwargs["return_components"]
            self.checkpoint = (
                SimpleNamespace(path=checkpoint, requested=kwargs["checkpoint"])
                if source == "checkpoint" else None
            )

        def __call__(self, record):
            identifier = record["_meta"]["id"]
            if identifier == self.fail_on:
                raise RuntimeError("interrupted fixture")
            calls.append(identifier)
            probabilities = {"q": {"a": 0.75, "b": 0.25}}
            result = {"probabilities": probabilities, "latency_ms": 1.0, "input_tokens": 4}
            if self.return_components:
                result["component_probabilities"] = {"choice": probabilities, "native": probabilities}
            return result

    monkeypatch.setattr(matrix, "LetterReadoutPredictor", Predictor)
    return Predictor, calls, checkpoint


def _matrix_files(output):
    return {path.relative_to(output): path.read_bytes() for path in output.rglob("*") if path.is_file()}


@pytest.mark.parametrize("suite,split,panel", [
    ("jevbench", "development", "jevbench_public"),
    ("transfer", "development", "transfer_calibration"),
    ("transfer", "test", "transfer_test"),
    ("typed", "test", "typed_test"),
    ("jevjudge", "test", "jevjudge_text"),
    ("jevjudge", "no-text", "jevjudge_text"),
])
def test_matrix_rejects_empty_panels_before_model_loading(
    matrix_inputs, matrix_cli, matrix_predictor, monkeypatch, suite, split, panel,
):
    paths, _, _, _ = matrix_inputs
    output, _ = matrix_cli
    predictor, calls, _ = matrix_predictor
    loaded = []

    def track_loading(**kwargs):
        loaded.append(True)
        return predictor(**kwargs)

    monkeypatch.setattr(matrix, "LetterReadoutPredictor", track_loading)
    if suite == "typed":
        path = paths[suite] / "all" / "test-00000-of-00001.parquet"
        pq.write_table(pq.read_table(path).slice(0, 0), path)
    else:
        path = paths[suite] / f"{'test' if split == 'no-text' else split}.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows = [row for row in rows if row["_meta"]["modality"] != "text"] if split == "no-text" else []
        write_jsonl(path, rows)
        manifest_path = paths[suite] / "manifest.json"
        manifest = read_json(manifest_path)
        manifest["files"][path.name] = {"sha256": digest(path), "records": len(rows)}
        write_json(manifest_path, manifest)

    with pytest.raises(ValueError, match=f"{panel}: evaluation dataset is empty"):
        matrix.main()

    assert not loaded
    assert not calls
    assert not list(output.iterdir())


@pytest.mark.parametrize("partial", [False, True], ids=["complete", "partial"])
def test_matrix_resume_rejects_empty_panel_without_replacing_results(
    matrix_inputs, matrix_cli, matrix_predictor, monkeypatch, partial,
):
    paths, _, _, _ = matrix_inputs
    output, _ = matrix_cli
    _, calls, _ = matrix_predictor
    if partial:
        evaluate_panel = matrix.evaluate

        def interrupt(name, *args, **kwargs):
            if name == "typed_test":
                raise RuntimeError("interrupted before typed_test")
            return evaluate_panel(name, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(matrix, "evaluate", interrupt)
            with pytest.raises(RuntimeError, match="interrupted before typed_test"):
                matrix.main()
        assert not (output / "typed_test").exists()
        assert not (output / "manifest.json").exists()
    else:
        matrix.main()
    original = _matrix_files(output)
    calls.clear()
    path = paths["typed"] / "all" / "test-00000-of-00001.parquet"
    pq.write_table(pq.read_table(path).slice(0, 0), path)
    monkeypatch.setattr(sys, "argv", [
        *sys.argv, "--resume", "--preexisting-code-revision", "fixture-code",
    ])

    def forbidden(**_kwargs):
        pytest.fail("empty resume dataset reached model loading")

    monkeypatch.setattr(matrix, "LetterReadoutPredictor", forbidden)
    with pytest.raises(ValueError, match="typed_test: evaluation dataset is empty"):
        matrix.main()

    assert not calls
    assert _matrix_files(output) == original


@pytest.mark.parametrize("matrix_cli", ["checkpoint"], indirect=True)
@pytest.mark.parametrize("dataset,flag,other", [
    ("jevbench_public", "--expected-jevbench-native-correct", "transfer_calibration"),
    ("transfer_calibration", "--expected-transfer-native-correct", "jevbench_public"),
])
@pytest.mark.parametrize("partial", [False, True], ids=["complete", "partial"])
def test_matrix_resume_checks_native_parity_before_model_loading(
    matrix_cli, matrix_predictor, monkeypatch, dataset, flag, other, partial,
):
    output, _ = matrix_cli
    _, calls, _ = matrix_predictor
    matrix.main()
    if partial:
        (output / other).rename(output.parent / f"retained-{other}")
    original = _matrix_files(output)
    calls.clear()
    args = [*sys.argv, "--resume", "--preexisting-code-revision", "fixture-code"]
    args[args.index(flag) + 1] = "0"
    monkeypatch.setattr(sys, "argv", args)

    def forbidden(**_kwargs):
        pytest.fail("failed native parity reached model loading")

    monkeypatch.setattr(matrix, "LetterReadoutPredictor", forbidden)
    with pytest.raises(RuntimeError, match=f"{dataset} native parity failed: expected 0, got 1"):
        matrix.main()

    assert not calls
    assert _matrix_files(output) == original
    if partial:
        assert not (output / other).exists()


@pytest.mark.parametrize("matrix_cli", ["checkpoint"], indirect=True)
@pytest.mark.parametrize("expected", [None, "0"], ids=["no-assertion", "zero-correct"])
def test_matrix_accepts_optional_native_parity_on_new_and_reused_reports(
    matrix_cli, matrix_predictor, monkeypatch, expected,
):
    output, _ = matrix_cli
    predictor, calls, _ = matrix_predictor
    predict = predictor.__call__

    def wrong_native(self, record):
        result = predict(self, record)
        result["component_probabilities"]["native"] = {"q": {"a": 0.25, "b": 0.75}}
        return result

    monkeypatch.setattr(predictor, "__call__", wrong_native)
    args = list(sys.argv)
    for flag in ("--expected-jevbench-native-correct", "--expected-transfer-native-correct"):
        index = args.index(flag)
        if expected is None:
            del args[index:index + 2]
        else:
            args[index + 1] = expected
    monkeypatch.setattr(sys, "argv", args)

    matrix.main()

    assert calls == ["jevbench", "transfer-dev", "transfer-test", "typed", "judge-text"]
    manifest = read_json(output / "manifest.json")
    assert all(report["components"]["native"]["clean"]["acc"] == 0
               for report in manifest["reports"].values())
    saved = {path: content for path, content in _matrix_files(output).items()
             if path.name != "manifest.json"}
    calls.clear()
    monkeypatch.setattr(sys, "argv", [
        *args, "--resume", "--preexisting-code-revision", "fixture-code",
    ])

    matrix.main()

    assert not calls
    resumed = read_json(output / "manifest.json")
    assert resumed["reports"] == manifest["reports"]
    assert set(resumed["protocol"]["resume"]["reused_datasets"]) == set(manifest["reports"])
    assert all((output / path).read_bytes() == content for path, content in saved.items())


@pytest.mark.parametrize("flag,value", [
    ("source", "different-model"), ("--base-load-path", "different-weights"),
    ("--device", "cuda"), ("--dtype", "bf16"), ("--attn", "eager"),
    ("--max-tokens", "32768"), ("--efficient-long-context-tokens", "4096"),
])
def test_matrix_resume_rejects_changed_inference_settings(
    matrix_cli, matrix_predictor, monkeypatch, flag, value,
):
    output, source = matrix_cli
    _, calls, _ = matrix_predictor
    matrix.main()
    original = _matrix_files(output)
    args = list(sys.argv)
    flag = f"--{source}" if flag == "source" else flag
    if flag in args:
        args[args.index(flag) + 1] = value
    else:
        args.extend([flag, value])
    monkeypatch.setattr(sys, "argv", [
        *args, "--resume", "--preexisting-code-revision", "fixture-code",
    ])
    calls.clear()

    with pytest.raises(RuntimeError, match="inference.*does not match"):
        matrix.main()

    assert not calls
    assert _matrix_files(output) == original


@pytest.mark.parametrize("matrix_cli", ["base"], indirect=True)
def test_matrix_resume_rejects_changed_base_revision(matrix_cli, matrix_predictor, monkeypatch):
    output, _ = matrix_cli
    _, calls, _ = matrix_predictor
    matrix.main()
    original = _matrix_files(output)
    calls.clear()
    monkeypatch.setattr(sys, "argv", [
        *sys.argv, "--revision", "different-revision", "--resume",
        "--preexisting-code-revision", "fixture-code",
    ])

    with pytest.raises(RuntimeError, match="inference.*does not match"):
        matrix.main()

    assert not calls
    assert _matrix_files(output) == original


@pytest.mark.parametrize("matrix_cli", ["checkpoint"], indirect=True)
@pytest.mark.parametrize("filename", ["adapter_model.safetensors", "head.pt", "adapter_config.json"])
def test_matrix_resume_rejects_changed_checkpoint_bytes(
    matrix_cli, matrix_predictor, monkeypatch, filename,
):
    output, _ = matrix_cli
    _, calls, checkpoint = matrix_predictor
    matrix.main()
    original = _matrix_files(output)
    (checkpoint / filename).write_bytes(b"changed checkpoint fixture")
    calls.clear()
    monkeypatch.setattr(sys, "argv", [
        *sys.argv, "--resume", "--preexisting-code-revision", "fixture-code",
    ])

    with pytest.raises(RuntimeError, match="inference.*does not match"):
        matrix.main()

    assert not calls
    assert _matrix_files(output) == original


@pytest.mark.parametrize("field,key", [
    ("base_loading", "override_config_sha256"), ("provenance", "chat_template_sha256"),
])
def test_matrix_resume_rejects_changed_resolved_model_provenance(
    matrix_cli, matrix_predictor, monkeypatch, field, key,
):
    output, _ = matrix_cli
    predictor, calls, _ = matrix_predictor
    matrix.main()
    original = _matrix_files(output)
    getattr(predictor, field)[key] = "changed"
    calls.clear()
    monkeypatch.setattr(sys, "argv", [
        *sys.argv, "--resume", "--preexisting-code-revision", "fixture-code",
    ])

    with pytest.raises(RuntimeError, match="inference.*does not match"):
        matrix.main()

    assert not calls
    assert _matrix_files(output) == original


def test_matrix_resume_rejects_reports_without_inference_provenance(
    matrix_cli, matrix_predictor, monkeypatch,
):
    output, _ = matrix_cli
    _, calls, _ = matrix_predictor
    matrix.main()
    report_path = output / "jevjudge_text" / "report.json"
    report = read_json(report_path)
    report.pop("inference", None)
    write_json(report_path, report)
    original = _matrix_files(output)
    calls.clear()
    monkeypatch.setattr(sys, "argv", [
        *sys.argv, "--resume", "--preexisting-code-revision", "fixture-code",
    ])

    with pytest.raises(RuntimeError, match="no inference provenance.*new output directory"):
        matrix.main()

    assert not calls
    assert _matrix_files(output) == original


@pytest.mark.parametrize("invalid", ["inference", "incomplete", "missing-revision"])
def test_matrix_resume_validates_later_reports_before_new_inference(
    matrix_cli, matrix_predictor, monkeypatch, capsys, invalid,
):
    output, _ = matrix_cli
    _, calls, _ = matrix_predictor
    matrix.main()
    first = output / "jevbench_public"
    for path in first.iterdir():
        path.unlink()
    first.rmdir()
    report_path = output / "jevjudge_text" / "report.json"
    if invalid == "inference":
        report = read_json(report_path)
        report["inference"] = {"model": "unrelated model"}
        write_json(report_path, report)
    elif invalid == "incomplete":
        report_path.unlink()
    original = _matrix_files(output)
    calls.clear()
    args = [*sys.argv, "--resume"]
    if invalid != "missing-revision":
        args.extend(["--preexisting-code-revision", "fixture-code"])
    monkeypatch.setattr(sys, "argv", args)

    if invalid == "missing-revision":
        with pytest.raises(SystemExit) as error:
            matrix.main()
        assert error.value.code == 2
        assert "--preexisting-code-revision is required" in capsys.readouterr().err
    else:
        message = "inference.*does not match" if invalid == "inference" else "cannot resume incomplete"
        with pytest.raises(RuntimeError, match=message):
            matrix.main()

    assert not calls
    assert not first.exists()
    assert _matrix_files(output) == original


@pytest.mark.parametrize("invalid,message", [
    ("missing-revision", "--preexisting-code-revision is required"),
    ("incomplete", "cannot resume incomplete"),
    ("wrong-dataset", "does not match requested resume dataset"),
    ("missing-component", "does not match requested resume dataset"),
    ("missing-input-fingerprint", "no input fingerprint"),
    ("changed-input-fingerprint", "input fingerprint does not match"),
    ("missing-inference", "no inference provenance"),
    ("missing-rows", "rows are missing or incomplete"),
    ("truncated-rows", "rows are missing or incomplete"),
])
def test_matrix_resume_rejects_invalid_reports_before_model_loading(
    matrix_cli, matrix_predictor, monkeypatch, capsys, invalid, message,
):
    output, _ = matrix_cli
    matrix.main()
    first = output / "jevbench_public"
    for path in first.iterdir():
        path.unlink()
    first.rmdir()
    destination = output / "jevjudge_text"
    report_path = destination / "report.json"
    report = read_json(report_path)
    if invalid == "incomplete":
        report_path.unlink()
    elif invalid == "missing-rows":
        (destination / "choice-rows.json").unlink()
    elif invalid == "truncated-rows":
        write_json(destination / "choice-rows.json", [])
    else:
        if invalid == "wrong-dataset":
            report["dataset"] = "unrelated-dataset"
        elif invalid == "missing-component":
            report["components"].pop("choice")
        elif invalid == "missing-input-fingerprint":
            report.pop("records_sha256")
        elif invalid == "changed-input-fingerprint":
            report["records_sha256"] = "different-inputs"
        elif invalid == "missing-inference":
            report.pop("inference")
        write_json(report_path, report)
    original = _matrix_files(output)
    args = [*sys.argv, "--resume"]
    if invalid != "missing-revision":
        args.extend(["--preexisting-code-revision", "fixture-code"])
    monkeypatch.setattr(sys, "argv", args)

    def forbidden(**_kwargs):
        pytest.fail("invalid resume report reached model loading")

    monkeypatch.setattr(matrix, "LetterReadoutPredictor", forbidden)
    if invalid == "missing-revision":
        with pytest.raises(SystemExit) as error:
            matrix.main()
        assert error.value.code == 2
        assert message in capsys.readouterr().err
    else:
        with pytest.raises(RuntimeError, match=message):
            matrix.main()

    assert not first.exists()
    assert _matrix_files(output) == original


@pytest.mark.parametrize("matrix_cli,filename", [
    ("base", "report.json"), ("base", "choice-rows.json"),
    ("checkpoint", "report.json"), ("checkpoint", "choice-rows.json"),
    ("checkpoint", "native-rows.json"),
], indirect=["matrix_cli"])
@pytest.mark.parametrize("damage", ["truncated", "invalid-encoding", "wrong-shape", "null"])
def test_matrix_resume_identifies_malformed_result_before_model_loading(
    matrix_cli, matrix_predictor, monkeypatch, filename, damage,
):
    output, _ = matrix_cli
    matrix.main()
    first = output / "jevbench_public"
    for path in first.iterdir():
        path.unlink()
    first.rmdir()
    destination = output / "jevjudge_text"
    damaged = destination / filename
    if damage == "truncated":
        damaged.write_text('{"unfinished":')
    elif damage == "invalid-encoding":
        damaged.write_bytes(b"\xff")
    elif damage == "wrong-shape":
        # A one-key object has the expected row count but is not a row array.
        write_json(damaged, [] if filename == "report.json" else {"wrong": 0})
    else:
        write_json(damaged, None)
    original = _matrix_files(output)
    monkeypatch.setattr(sys, "argv", [
        *sys.argv, "--resume", "--preexisting-code-revision", "fixture-code",
    ])

    def forbidden(**_kwargs):
        pytest.fail("malformed resume result reached model loading")

    monkeypatch.setattr(matrix, "LetterReadoutPredictor", forbidden)
    with pytest.raises(RuntimeError) as error:
        matrix.main()

    assert str(damaged) in str(error.value)
    assert f"preserve or move {destination} aside before retrying" in str(error.value)
    if damage in ("truncated", "invalid-encoding"):
        assert isinstance(error.value.__cause__, ValueError)
    else:
        kind = "object" if filename == "report.json" else "array"
        assert f"expected a JSON {kind}" in str(error.value)
    assert not first.exists()
    assert _matrix_files(output) == original


@pytest.mark.parametrize("matrix_cli", ["checkpoint"], indirect=True)
@pytest.mark.parametrize("filename", ["report.json", "choice-rows.json", "native-rows.json"])
def test_matrix_resume_identifies_result_read_error(
    matrix_cli, matrix_predictor, monkeypatch, filename,
):
    output, _ = matrix_cli
    matrix.main()
    unreadable = output / "jevjudge_text" / filename
    original = _matrix_files(output)
    read = matrix.read_json

    def fail_read(path):
        if path == unreadable:
            raise PermissionError("fixture file access denied")
        return read(path)

    def forbidden(**_kwargs):
        pytest.fail("unreadable resume result reached model loading")

    monkeypatch.setattr(matrix, "read_json", fail_read)
    monkeypatch.setattr(matrix, "LetterReadoutPredictor", forbidden)
    monkeypatch.setattr(sys, "argv", [
        *sys.argv, "--resume", "--preexisting-code-revision", "fixture-code",
    ])
    with pytest.raises(RuntimeError) as error:
        matrix.main()

    assert str(unreadable) in str(error.value)
    assert isinstance(error.value.__cause__, PermissionError)
    assert _matrix_files(output) == original


def test_matrix_resumes_after_preserving_malformed_panel(
    matrix_cli, matrix_predictor, monkeypatch,
):
    output, _ = matrix_cli
    _, calls, _ = matrix_predictor
    matrix.main()
    expected = read_json(output / "manifest.json")
    destination = output / "jevjudge_text"
    (destination / "report.json").write_text('{"unfinished":')
    damaged = _matrix_files(destination)
    monkeypatch.setattr(sys, "argv", [
        *sys.argv, "--resume", "--preexisting-code-revision", "fixture-code",
    ])
    with pytest.raises(RuntimeError, match="cannot resume unreadable result"):
        matrix.main()

    preserved = output.parent / "preserved-jevjudge"
    destination.rename(preserved)
    unchanged = {path: data for path, data in _matrix_files(output).items()
                 if path.name != "manifest.json"}
    calls.clear()
    matrix.main()

    assert calls == ["judge-text"]
    assert _matrix_files(preserved) == damaged
    assert all(_matrix_files(output)[path] == data for path, data in unchanged.items())
    resumed = read_json(output / "manifest.json")
    assert set(resumed["protocol"]["resume"]["reused_datasets"]) == set(expected["reports"]) - {
        "jevjudge_text",
    }
    assert resumed["reports"]["jevjudge_text"]["components"] == expected["reports"]["jevjudge_text"]["components"]


def test_matrix_resumes_empty_output_without_a_preexisting_revision(
    matrix_cli, matrix_predictor, monkeypatch,
):
    output, _ = matrix_cli
    _, calls, _ = matrix_predictor
    output.mkdir()
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--resume"])

    matrix.main()

    assert calls == ["jevbench", "transfer-dev", "transfer-test", "typed", "judge-text"]
    manifest = read_json(output / "manifest.json")
    assert manifest["protocol"]["resume"]["reused_datasets"] == []
    assert set(manifest["protocol"]["resume"]["dataset_code_revisions"].values()) == {"fixture-code"}


def test_matrix_resumes_interrupted_run_without_a_final_manifest(
    matrix_cli, matrix_predictor, monkeypatch,
):
    output, _ = matrix_cli
    predictor, calls, _ = matrix_predictor
    predictor.fail_on = "transfer-test"
    with pytest.raises(RuntimeError, match="interrupted fixture"):
        matrix.main()
    assert not (output / "manifest.json").exists()
    saved = _matrix_files(output / "jevbench_public")
    # The existing contract requires moving an incomplete panel aside.
    (output / "transfer_test").rename(output.parent / "incomplete-transfer")
    predictor.fail_on = None
    calls.clear()
    monkeypatch.setattr(sys, "argv", [
        *sys.argv, "--resume", "--preexisting-code-revision", "fixture-code",
    ])

    matrix.main()

    assert calls == ["transfer-test", "typed", "judge-text"]
    assert _matrix_files(output / "jevbench_public") == saved
    manifest = read_json(output / "manifest.json")
    assert manifest["protocol"]["resume"]["reused_datasets"] == [
        "jevbench_public", "transfer_calibration",
    ]


def test_matrix_resume_rejects_changed_runtime(matrix_cli, matrix_predictor, monkeypatch):
    output, _ = matrix_cli
    _, calls, _ = matrix_predictor
    matrix.main()
    original = _matrix_files(output)
    calls.clear()
    monkeypatch.setattr(matrix.platform, "python_version", lambda: "different-version")
    monkeypatch.setattr(sys, "argv", [
        *sys.argv, "--resume", "--preexisting-code-revision", "fixture-code",
    ])

    with pytest.raises(RuntimeError, match="inference.*does not match"):
        matrix.main()

    assert not calls
    assert _matrix_files(output) == original


def test_matrix_keeps_model_provenance_captured_before_inference(
    matrix_cli, matrix_predictor, monkeypatch,
):
    output, source = matrix_cli
    predictor, _, checkpoint = matrix_predictor
    expected_files = {path.name: digest(path) for path in checkpoint.iterdir()}
    call = predictor.__call__

    def mutate(self, record):
        result = call(self, record)
        predictor.base_loading["override_config_sha256"] = "changed during inference"
        predictor.provenance["chat_template_sha256"] = "changed during inference"
        for path in checkpoint.iterdir():
            path.write_bytes(b"changed after model loading")
        return result

    monkeypatch.setattr(predictor, "__call__", mutate)
    matrix.main()

    manifest = read_json(output / "manifest.json")
    assert manifest["base_loading"]["override_config_sha256"] == "original"
    assert manifest["predictor"]["chat_template_sha256"] == "original"
    for name, report in manifest["reports"].items():
        assert read_json(output / name / "report.json") == report
        assert report["inference"]["base_loading"] == manifest["base_loading"]
        assert report["inference"]["predictor"] == manifest["predictor"]
        assert report["inference"]["checkpoint_artifacts"] == manifest["checkpoint_artifacts"]
    if source == "checkpoint":
        assert {
            name: evidence["sha256"] for name, evidence in manifest["checkpoint_artifacts"]["files"].items()
        } == expected_files
