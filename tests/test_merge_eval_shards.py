"""Shard merging preserves the results of evaluating the whole population."""
import json
import math
import sys
from pathlib import Path

import pytest

from jevany.benchmark import evaluate_records
from jevany.checkpoint import LoadOptions
from jevany.suite import digest, read_json, read_jsonl, write_json, write_jsonl
from scripts import eval_multimodal, merge_eval_shards, report_multimodal_eval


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


def make_records(count):
    return [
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


def make_shards(tmp_path, monkeypatch, count=2, indices=(0, 1, 2), *, records=None, media_budgets=None):
    records = make_records(count) if records is None else records
    suite = tmp_path / "suite"
    suite.mkdir()
    split = suite / "development.jsonl"
    write_jsonl(split, records)
    write_json(suite / "manifest.json", {
        "name": "fixture",
        "files": {split.name: {"sha256": digest(split), "records": len(records)}},
    })
    run = tmp_path / "checkpoint"
    run.mkdir()
    root = tmp_path / "shards"
    monkeypatch.setattr(eval_multimodal, "LocalPredictor", Predictor)
    for directory_index, shard_index in enumerate(indices):
        if media_budgets is not None:
            budget = media_budgets[directory_index]
            if budget is None:
                monkeypatch.delenv("JEVANY_MEDIA", raising=False)
            else:
                monkeypatch.setenv("JEVANY_MEDIA", budget)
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


@pytest.fixture(params=["directory", "file", "symlink", "dangling-symlink"])
def occupied_output(tmp_path, request):
    output = tmp_path / "occupied"
    if request.param == "directory":
        output.mkdir()
        retained = output / "report.json"
    elif request.param == "file":
        retained = output
    else:
        target = tmp_path / "target"
        output.symlink_to(target, target_is_directory=True)
        if request.param == "symlink":
            target.mkdir()
        retained = target / "report.json"
    if request.param != "dangling-symlink":
        retained.write_text("existing result", encoding="utf-8")

    yield output

    if request.param in ("symlink", "dangling-symlink"):
        assert output.is_symlink() and output.readlink() == target
    if request.param == "dangling-symlink":
        assert not target.exists()
    else:
        assert retained.read_text(encoding="utf-8") == "existing result"


def test_evaluation_rejects_occupied_output_before_loading(
    occupied_output, tmp_path, monkeypatch, capsys,
):
    def forbidden(*_args, **_kwargs):
        pytest.fail("suite or predictor was loaded for an occupied output path")

    monkeypatch.setattr(eval_multimodal, "verify_suite_artifacts", forbidden)
    monkeypatch.setattr(eval_multimodal, "load_split", forbidden)
    monkeypatch.setattr(eval_multimodal, "LocalPredictor", forbidden)
    monkeypatch.setattr(sys, "argv", [
        "eval_multimodal.py", "--run", "unused-checkpoint",
        "--suite", str(tmp_path / "unused-suite"), "--out", str(occupied_output),
        "--device", "cpu",
    ])

    with pytest.raises(SystemExit) as stopped:
        eval_multimodal.main()

    assert stopped.value.code == 2
    error = capsys.readouterr().err
    assert "--out already exists" in error and str(occupied_output) in error


def test_merge_rejects_occupied_output_before_reading_shards(
    occupied_output, tmp_path, monkeypatch,
):
    root, _, _ = make_shards(tmp_path, monkeypatch)

    def forbidden(*_args, **_kwargs):
        pytest.fail("shard data was loaded for an occupied output path")

    monkeypatch.setattr(merge_eval_shards, "read_json", forbidden)
    with pytest.raises(FileExistsError) as stopped:
        merge(root, occupied_output, monkeypatch)

    assert str(occupied_output) in str(stopped.value)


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


@pytest.mark.parametrize("variant", ["permuted", "contrastive"])
@pytest.mark.parametrize("num_shards", [1, 2, 4])
def test_related_records_stay_together_and_merge_matches_unsharded(
    tmp_path, monkeypatch, variant, num_shards,
):
    records = make_records(6)
    # Interleave three groups so a row-based shard can separate each sibling.
    for index, record in enumerate(records):
        group = f"group-{index % 3}"
        record["_meta"]["group_id"] = group
        if variant == "permuted" and index >= 3:
            record["_meta"].update(variant="permuted", parent_id=records[index - 3]["_meta"]["id"])
            record["questions"]["q"]["criteria"] = {"b": "B", "a": "A"}
            record["questions"]["q"]["label"] = records[index - 3]["questions"]["q"]["label"]
        elif variant == "contrastive":
            record["_meta"].update(pair_id=group, sibling="a" if index < 3 else "b")

    root, records, run = make_shards(
        tmp_path, monkeypatch, indices=tuple(range(num_shards)), records=records,
    )
    expected, rows = evaluate_records(records, Predictor(run), tmp_path / "unsharded")
    output = tmp_path / "merged"
    merge(root, output, monkeypatch)

    report = read_json(output / "report.json")
    assert {key: report[key] for key in expected} == expected
    assert read_json(output / "rows.json") == rows
    assert (output / "predictions.jsonl").read_text() == (
        tmp_path / "unsharded" / "predictions.jsonl"
    ).read_text()
    membership = {}
    for shard_index in range(num_shards):
        shard_rows = read_json(root / f"shard-{shard_index:03d}" / "rows.json")
        assert [row["id"] for row in shard_rows] == sorted(row["id"] for row in shard_rows)
        for row in shard_rows:
            assert membership.setdefault((row["source"], row["group"]), shard_index) == shard_index
    assert len(membership) == 3


def test_sharding_keeps_groups_from_different_sources_independent(tmp_path, monkeypatch):
    records = make_records(4)
    for index, record in enumerate(records):
        record["_meta"].update(source=f"source-{index % 2}", group_id="shared-group-name")

    root, _, _ = make_shards(tmp_path, monkeypatch, indices=(0, 1), records=records)

    for shard_index in range(2):
        rows = read_json(root / f"shard-{shard_index:03d}" / "rows.json")
        assert [row["id"] for row in rows] == [
            record["_meta"]["id"] for record in records
            if record["_meta"]["source"] == f"source-{shard_index}"
        ]


def test_sharding_still_rejects_an_incomplete_contrastive_pair(tmp_path, monkeypatch):
    records = make_records(1)
    records[0]["_meta"].update(pair_id="missing-sibling", sibling="a")

    with pytest.raises(ValueError, match="incomplete contrastive pair"):
        make_shards(tmp_path, monkeypatch, indices=(0, 1), records=records)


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


@pytest.mark.parametrize("env,overrides", [
    ({}, {}),
    ({
        "JEVANY_DTYPE": "bf16", "JEVANY_MERGE": "0", "JEVANY_ATTN": "eager",
        "JEVANY_LORA_SCALE": "0.5", "JEVANY_TEMPERATURE": "2",
        "JEVANY_BASE_LOAD_PATH": "/node-local/private/base",
        "JEVANY_MERGE_BF16": "1", "JEVANY_COMPILE": "default",
        "JEVANY_DEVICE_MAP": "auto", "JEVANY_MAX_MEMORY_GIB": "8",
    }, {
        "dtype": "torch.bfloat16", "merge": False, "attn": "eager",
        "lora_scale": 0.5, "temperature": 2.0, "base_load_path_used": True,
        "merge_bf16": True, "compile_mode": "default",
        "device_map": "auto", "max_memory_gib": 8.0,
    }),
    ({
        "JEVANY_CUDA_GRAPHS": "1", "JEVANY_CUDA_GRAPH_MAX_TOKENS": "512",
        "JEVANY_FUSED_KERNELS": "1",
    }, {"cuda_graphs": True, "cuda_graph_max_tokens": 512, "fused_kernels": True}),
], ids=["defaults", "dtype-compile-placement", "graphs-fused-kernels"])
def test_evaluation_and_merge_preserve_loading_options(tmp_path, monkeypatch, env, overrides):
    options = LoadOptions.from_env(env)
    monkeypatch.setattr(LoadOptions, "from_env", lambda: options)
    root, _, _ = make_shards(tmp_path, monkeypatch)
    expected = {
        "dtype": None, "merge": True, "attn": None,
        "lora_scale": 1.0, "temperature": None, "base_load_path_used": False,
        "merge_bf16": False, "compile_mode": None,
        "device_map": None, "max_memory_gib": None,
        "cuda_graphs": False, "cuda_graph_max_tokens": 2048, "fused_kernels": False,
        **overrides,
    }

    for shard in root.iterdir():
        assert read_json(shard / "report.json")["load_options"] == expected
    output = tmp_path / "merged"
    merge(root, output, monkeypatch)
    assert read_json(output / "report.json")["load_options"] == expected


@pytest.mark.parametrize("budgets,expected", [
    ((None, "capped", " CAPPED "), "capped"),
    (("full", " FULL ", "full"), "full"),
])
def test_evaluation_and_merge_preserve_media_budget(tmp_path, monkeypatch, budgets, expected):
    root, _, _ = make_shards(tmp_path, monkeypatch, media_budgets=budgets)
    for shard in root.iterdir():
        assert read_json(shard / "report.json")["media_budget"] == expected

    output = tmp_path / "merged"
    merge(root, output, monkeypatch)
    assert read_json(output / "report.json")["media_budget"] == expected


@pytest.mark.parametrize("count", [1, 2], ids=["empty-second-shard", "nonempty-shards"])
def test_merge_rejects_different_media_budgets(tmp_path, monkeypatch, count):
    root, _, _ = make_shards(
        tmp_path, monkeypatch, count=count, indices=(0, 1), media_budgets=("capped", "full"),
    )
    output = tmp_path / "merged"
    with pytest.raises(ValueError, match="shard provenance differs for media_budget"):
        merge(root, output, monkeypatch)
    assert not output.exists()


@pytest.mark.parametrize("missing_indices", [(0,), (2,), (0, 1, 2)])
def test_merge_handles_legacy_media_provenance(tmp_path, monkeypatch, missing_indices):
    root, _, _ = make_shards(tmp_path, monkeypatch, media_budgets=(None, None, None))
    for index in missing_indices:
        path = root / f"shard-{index:03d}" / "report.json"
        report = read_json(path)
        report.pop("media_budget", None)
        write_json(path, report)
    output = tmp_path / "merged"
    if len(missing_indices) == 3:
        merge(root, output, monkeypatch)
        assert read_json(output / "report.json")["media_budget"] is None
    else:
        with pytest.raises(ValueError, match="shard provenance differs for media_budget"):
            merge(root, output, monkeypatch)
        assert not output.exists()


@pytest.mark.parametrize("budget", ["", "invalid"])
def test_evaluation_rejects_invalid_media_budget_before_loading(tmp_path, monkeypatch, budget):
    def forbidden(*_args, **_kwargs):
        pytest.fail("predictor loaded with an invalid media budget")

    monkeypatch.setattr(Predictor, "__init__", forbidden)
    monkeypatch.setenv("JEVANY_MEDIA", budget)
    with pytest.raises(ValueError, match="JEVANY_MEDIA must be one of capped, full"):
        make_shards(tmp_path, monkeypatch)
    assert not (tmp_path / "shards").exists()


def make_ablation_reports(tmp_path, monkeypatch, budget):
    root, _, _ = make_shards(tmp_path, monkeypatch, indices=(0,), media_budgets=(budget,))
    report = read_json(root / "shard-000" / "report.json")
    rows = read_json(root / "shard-000" / "rows.json")
    for mode in ("full", "blank", "shuffled"):
        (tmp_path / mode).mkdir()
        mode_report = {**report, "mode": mode, "ablation": {"mode": mode}}
        if budget is None:
            mode_report.pop("media_budget", None)
        write_json(tmp_path / mode / "report.json", mode_report)
        write_json(tmp_path / mode / "rows.json", rows)


def report_ablations(tmp_path, monkeypatch):
    output = tmp_path / "comparison.json"
    monkeypatch.setattr(sys, "argv", [
        "report_multimodal_eval.py", "--suite", str(tmp_path / "suite"),
        "--full", str(tmp_path / "full"), "--blank", str(tmp_path / "blank"),
        "--shuffled", str(tmp_path / "shuffled"), "--samples", "10", "--out", str(output),
    ])
    report_multimodal_eval.main()
    return read_json(output)


@pytest.mark.parametrize("budget", ["capped", "full", None], ids=["capped", "full", "legacy"])
def test_ablation_report_preserves_media_budget(tmp_path, monkeypatch, budget):
    make_ablation_reports(tmp_path, monkeypatch, budget)
    report = report_ablations(tmp_path, monkeypatch)
    assert report["evaluation"]["media_budget"] == budget


@pytest.mark.parametrize("mode", ["full", "blank", "shuffled"])
@pytest.mark.parametrize("budget", ["full", None], ids=["different-budget", "legacy"])
def test_ablation_report_rejects_mixed_media_budgets(tmp_path, monkeypatch, mode, budget):
    make_ablation_reports(tmp_path, monkeypatch, "capped")
    path = tmp_path / mode / "report.json"
    report = read_json(path)
    if budget is None:
        report.pop("media_budget", None)
    else:
        report["media_budget"] = budget
    write_json(path, report)

    with pytest.raises(ValueError, match="full and ablation provenance differs for media_budget"):
        report_ablations(tmp_path, monkeypatch)
    assert not (tmp_path / "comparison.json").exists()


@pytest.mark.parametrize("left,right", [
    ({}, {"merge_bf16": True}),
    ({}, {"compile_mode": "default"}),
    ({}, {"device_map": "auto"}),
    ({"device_map": "auto", "max_memory_gib": 8},
     {"device_map": "auto", "max_memory_gib": 16}),
    ({}, {"cuda_graphs": True}),
    ({"cuda_graphs": True, "cuda_graph_max_tokens": 512},
     {"cuda_graphs": True, "cuda_graph_max_tokens": 1024}),
    ({}, {"fused_kernels": True}),
], ids=["merge-bf16", "compile", "placement", "memory-budget", "graphs", "graph-limit", "fused-kernels"])
@pytest.mark.parametrize("count", [1, 2], ids=["empty-second-shard", "nonempty-shards"])
def test_merge_rejects_different_loading_options(tmp_path, monkeypatch, left, right, count):
    options = iter((LoadOptions(**left), LoadOptions(**right)))
    monkeypatch.setattr(LoadOptions, "from_env", lambda: next(options))
    root, _, _ = make_shards(tmp_path, monkeypatch, count=count, indices=(0, 1))
    output = tmp_path / "merged"

    with pytest.raises(ValueError, match="shard provenance differs for load_options"):
        merge(root, output, monkeypatch)

    assert not output.exists()


@pytest.mark.parametrize("changed_file", ["development.jsonl", "manifest.json"])
def test_merge_rejects_a_suite_changed_after_evaluation(tmp_path, monkeypatch, changed_file):
    root, records, _ = make_shards(tmp_path, monkeypatch)
    suite = tmp_path / "suite"
    manifest_path = suite / "manifest.json"
    manifest = read_json(manifest_path)
    if changed_file == "development.jsonl":
        # A rebuilt suite can keep every ID while changing the correct answers.
        records[0]["questions"]["q"]["label"] = "a"
        split = suite / changed_file
        write_jsonl(split, records)
        manifest["files"][split.name]["sha256"] = digest(split)
    else:
        manifest["holdout_sources"] = ["fixture"]
    write_json(manifest_path, manifest)
    output = tmp_path / "merged"

    with pytest.raises(ValueError, match="suite checksum differs from shard provenance"):
        merge(root, output, monkeypatch)

    assert not output.exists()


@pytest.mark.parametrize("field,filename", [
    ("suite_manifest_sha256", "manifest.json"),
    ("split_sha256", "development.jsonl"),
])
def test_merge_rejects_shared_incorrect_suite_provenance(tmp_path, monkeypatch, field, filename):
    root, _, _ = make_shards(tmp_path, monkeypatch)
    for shard in root.iterdir():
        path = shard / "report.json"
        report = read_json(path)
        report[field] = "0" * 64
        write_json(path, report)
    output = tmp_path / "merged"

    with pytest.raises(ValueError, match=f"suite checksum differs from shard provenance:.*{filename}"):
        merge(root, output, monkeypatch)

    assert not output.exists()


@pytest.mark.parametrize("predictor_method", ["__init__", "__call__"], ids=["loading", "inference"])
def test_evaluation_keeps_original_suite_provenance(tmp_path, monkeypatch, predictor_method):
    suite = tmp_path / "suite"
    manifest_path = suite / "manifest.json"
    split = suite / "development.jsonl"
    original_hashes = {}
    original_method = getattr(Predictor, predictor_method)

    def rebuild_suite(self, *args):
        if not original_hashes:
            original_hashes.update(
                suite_manifest_sha256=digest(manifest_path),
                split_sha256=digest(split),
            )
            records = read_jsonl(split)
            records[0]["questions"]["q"]["label"] = "a"
            write_jsonl(split, records)
            manifest = read_json(manifest_path)
            manifest["files"][split.name]["sha256"] = digest(split)
            write_json(manifest_path, manifest)
        return original_method(self, *args)

    monkeypatch.setattr(Predictor, predictor_method, rebuild_suite)
    root, _, _ = make_shards(tmp_path, monkeypatch, indices=(0,))
    report = read_json(root / "shard-000" / "report.json")
    # Predictions still use the old in-memory records after the suite is rebuilt.
    assert read_json(root / "shard-000" / "rows.json")[0]["label"] == 1
    assert read_jsonl(split)[0]["questions"]["q"]["label"] == "a"
    output = tmp_path / "merged"

    with pytest.raises(ValueError, match="suite checksum differs from shard provenance"):
        merge(root, output, monkeypatch)

    assert not output.exists()
    assert {field: report[field] for field in original_hashes} == original_hashes


@pytest.mark.parametrize("filename", [
    "adapter_model.safetensors", "adapter_model.bin", "head.pt", "adapter_config.json",
])
def test_evaluation_keeps_loaded_model_provenance(tmp_path, monkeypatch, filename):
    original_init, original_predict = Predictor.__init__, Predictor.__call__
    loaded = {}

    def load(self, *args):
        original_init(self, *args)
        artifact = self.run / filename
        artifact.write_bytes(b"original checkpoint fixture")
        self.base_loading = {"canonical_base": "fixture", "config": {"revision": "original"}}
        loaded["sha256"] = digest(artifact)

    def replace_after_loading(self, record):
        (self.run / filename).write_bytes(b"replacement checkpoint fixture")
        self.base_loading["config"]["revision"] = "replacement"
        return original_predict(self, record)

    monkeypatch.setattr(Predictor, "__init__", load)
    monkeypatch.setattr(Predictor, "__call__", replace_after_loading)
    root, _, run = make_shards(tmp_path, monkeypatch, count=1, indices=(0,))
    report = read_json(root / "shard-000" / "report.json")

    assert digest(run / filename) != loaded["sha256"]
    assert report["checkpoint"] == {
        "requested": str(run), "resolved": str(run),
        "artifacts": {filename: loaded["sha256"]},
    }
    assert report["base_loading"] == {
        "canonical_base": "fixture", "config": {"revision": "original"},
    }


def test_merge_rejects_checkpoints_replaced_during_inference(tmp_path, monkeypatch):
    original_init, original_predict = Predictor.__init__, Predictor.__call__
    loaded_hashes = []

    def load(self, *args):
        original_init(self, *args)
        artifact = self.run / "head.pt"
        if not artifact.exists():
            artifact.write_bytes(b"original checkpoint fixture")
        loaded_hashes.append(digest(artifact))

    def replace_after_loading(self, record):
        (self.run / "head.pt").write_bytes(b"replacement checkpoint fixture")
        return original_predict(self, record)

    monkeypatch.setattr(Predictor, "__init__", load)
    monkeypatch.setattr(Predictor, "__call__", replace_after_loading)
    root, _, _ = make_shards(tmp_path, monkeypatch, count=2, indices=(0, 1))
    assert len(set(loaded_hashes)) == 2
    output = tmp_path / "merged"

    with pytest.raises(ValueError, match="shard provenance differs for checkpoint"):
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
