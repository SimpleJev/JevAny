"""Training-time evaluation suites must not contain training requests."""
import copy
import json

import pytest

from jevany.data import load_records
from jevany.datasets import init_starter
from jevany.suite import digest, write_json, write_jsonl
from jevany.train import main


def write_partition(directory, split, records):
    directory.mkdir(exist_ok=True)
    path = directory / f"{split}.jsonl"
    write_jsonl(path, records)
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {
        "files": {}, "base_revisions": {"Qwen/Qwen3.8-27B": "test-revision"},
        "trainable_sources": ["jevany_starter"],
    }
    manifest["files"][path.name] = {"records": len(records), "sha256": digest(path)}
    write_json(manifest_path, manifest)
    return path


@pytest.fixture
def evaluation_inputs(tmp_path):
    starter = init_starter(tmp_path / "starter")
    training = load_records(starter / "train.jsonl")
    validation = load_records(starter / "development.jsonl")
    data = tmp_path / "custom.jsonl"
    write_jsonl(data, training[:1])
    suite, transfer = tmp_path / "suite", tmp_path / "transfer"
    write_partition(suite, "train", training[1:])
    write_partition(suite, "calibration", validation[:4])
    write_partition(suite, "development", validation[4:])
    write_partition(transfer, "development", validation)
    return data, suite, transfer, training


def training_args(inputs, output, kind):
    data, suite, transfer, _ = inputs
    args = ["--out", str(output), "--device", "cpu", "--backbone-adapter", "text",
            "--eval-every-steps", "1", "--eval-transfer-suite", str(transfer)]
    if kind in ("custom", "replay"):
        args += ["--data", str(data), "--eval-suite", str(suite)]
    if kind in ("suite", "replay"):
        args += ["--suite", str(suite)]
    if kind == "replay":
        args += ["--replay", "23"]
    return args


@pytest.mark.parametrize("kind", ["custom", "suite", "replay"])
@pytest.mark.parametrize("panel", ["calibration", "development", "transfer"])
@pytest.mark.parametrize("dry_run", [False, True])
def test_training_rejects_overlapping_evaluation_suites_before_loading(
    evaluation_inputs, tmp_path, monkeypatch, kind, panel, dry_run,
):
    data, suite, transfer, training = evaluation_inputs
    overlap = copy.deepcopy(training[0 if kind == "custom" else 1])
    overlap["_meta"].update(id="evaluation/copy", group_id="evaluation/copy", source="evaluation")
    directory, split = (transfer, "development") if panel == "transfer" else (suite, panel)
    path = write_partition(directory, split, [overlap])
    before = {path: path.read_bytes() for path in tmp_path.rglob("*.json*")}
    output = tmp_path / "run"
    args = training_args(evaluation_inputs, output, kind)
    if dry_run:
        args.append("--dry-run")
    monkeypatch.setattr("jevany.train.load_preprocessor",
                        lambda *args, **kwargs: pytest.fail("overlap must fail before model loading"))

    with pytest.raises(ValueError, match="overlaps training data") as error:
        main(args)

    assert str(path) in str(error.value)
    assert not output.exists()
    assert all(path.read_bytes() == content for path, content in before.items())


@pytest.mark.parametrize("kind", ["custom", "suite", "replay"])
@pytest.mark.parametrize("evaluation", ["periodic", "before-start"])
def test_training_accepts_disjoint_evaluation_suites(evaluation_inputs, tmp_path, kind, evaluation):
    output = tmp_path / "run"
    args = training_args(evaluation_inputs, output, kind)
    if evaluation == "before-start":
        args[args.index("--eval-every-steps") + 1] = "0"
        args.append("--eval-before-start")

    assert main([*args, "--dry-run"]) == output
    assert not output.exists()


def test_custom_training_does_not_reject_overlap_with_unused_suite_training(evaluation_inputs, tmp_path):
    _, suite, _, training = evaluation_inputs
    write_partition(suite, "development", training[1:2])
    output = tmp_path / "run"
    args = training_args(evaluation_inputs, output, "custom")

    assert main([*args, "--suite", str(suite), "--dry-run"]) == output
    assert not output.exists()


def test_unused_evaluation_suites_do_not_block_training(evaluation_inputs, tmp_path):
    _, suite, transfer, training = evaluation_inputs
    write_partition(suite, "development", training[:1])
    write_partition(transfer, "development", training[:1])
    output = tmp_path / "run"
    args = training_args(evaluation_inputs, output, "custom")
    args[args.index("--eval-every-steps") + 1] = "0"

    assert main([*args, "--dry-run"]) == output
    assert not output.exists()


@pytest.mark.parametrize("panel", ["suite", "data", "transfer"])
@pytest.mark.parametrize("allow_overlap", [False, True])
def test_training_overlap_requires_an_explicit_diagnostic_opt_in(
    evaluation_inputs, tmp_path, panel, allow_overlap,
):
    data, suite, transfer, training = evaluation_inputs
    output = tmp_path / "run"
    args = ["--data", str(data), "--out", str(output), "--eval-every-steps", "1", "--dry-run"]
    if panel == "suite":
        write_partition(suite, "calibration", training[:1])
        args += ["--eval-suite", str(suite)]
    else:
        args += ["--eval-data", str(data if panel == "data" else suite / "development.jsonl")]
        if panel == "transfer":
            write_partition(transfer, "development", training[:1])
            args += ["--eval-transfer-suite", str(transfer)]
    if allow_overlap:
        args.append("--allow-eval-overlap")
        assert main(args) == output
    else:
        with pytest.raises(ValueError, match="overlaps training data"):
            main(args)
    assert not output.exists()


@pytest.mark.parametrize("invalid", ["empty", "checksum"])
def test_overlap_opt_in_preserves_evaluation_suite_validation(evaluation_inputs, tmp_path, invalid):
    _, suite, _, _ = evaluation_inputs
    if invalid == "empty":
        write_partition(suite, "calibration", [])
        message = "empty evaluation partition"
    else:
        with (suite / "calibration.jsonl").open("a") as stream:
            stream.write("\n")
        message = "suite checksum mismatch"
    output = tmp_path / "run"
    args = training_args(evaluation_inputs, output, "custom")

    with pytest.raises(ValueError, match=message):
        main([*args, "--allow-eval-overlap", "--dry-run"])
    assert not output.exists()


def test_training_with_disjoint_evaluation_suites_saves_reports(evaluation_inputs, tiny_run, tmp_path):
    root, _, _ = tiny_run
    output = tmp_path / "run"
    args = training_args(evaluation_inputs, output, "custom") + [
        "--base", str(root / "base"), "--lora", "2", "--head-dim", "8", "--lora-targets", "qv",
        "--max-steps", "1", "--accum", "1", "--p-none", "0", "--p-none-distract", "0", "--p-distract", "0",
    ]

    assert main(args) == output

    evaluation = output / "training_eval" / "step-000001"
    summary = json.loads((evaluation / "summary.json").read_text())
    assert summary["calibration_fitted"]
    assert summary["coverage"]["evaluated_records"] == 4
    assert summary["transfer"]["coverage"]["evaluated_records"] == 8
    assert (evaluation / "calibration" / "report.json").is_file()
    assert (output / "head.pt").is_file()
