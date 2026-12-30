"""Local accuracy and latency reports retain the settings passed to inference."""
import os
from types import SimpleNamespace

import pytest

from jevany import benchmark, letter_predictor
from jevany.checkpoint import LoadOptions
from jevany.data import load_records
from jevany.suite import digest, read_json, write_json, write_jsonl
from scripts import benchmark_latency


DEFAULT_LOADING = {
    "dtype": None, "merge": True, "attn": None,
    "lora_scale": 1.0, "temperature": None, "base_load_path_used": False,
    "merge_bf16": False, "compile_mode": None,
    "device_map": None, "max_memory_gib": None,
    "cuda_graphs": False, "cuda_graph_max_tokens": 2048, "fused_kernels": False,
}


@pytest.fixture(params=[
    ("accuracy", "native"), ("accuracy", "choice"),
    ("latency", "native"), ("latency", "choice"),
], ids=lambda value: "-".join(value))
def local_report(request, tmp_path, monkeypatch):
    kind, readout = request.param
    for name in tuple(os.environ):
        if name.startswith("JEVANY_"):
            monkeypatch.delenv(name)
    data = tmp_path / "labelled.jsonl"
    write_jsonl(data, [{
        "state": "evidence", "questions": {"q": {"type": "noul", "label": True}},
    }])
    suite = tmp_path / "suite"
    suite.mkdir()
    split = suite / "development.jsonl"
    write_jsonl(split, load_records(data))
    write_json(suite / "manifest.json", {
        "files": {split.name: {"sha256": digest(split), "records": 1}},
    })
    loaded = []

    class Predictor:
        temperature = 1.0
        native_weight = 0.0
        provenance = {"method": "fixture"}

        def __init__(self, *args, **kwargs):
            loaded.append(args[2] if args else kwargs["options"])

        def __call__(self, record):
            return {"probabilities": {"q": {"false": 0.2, "true": 0.8}},
                    "latency_ms": 2.0, "input_tokens": 3}

    monkeypatch.setattr(benchmark, "LocalPredictor", Predictor)
    monkeypatch.setattr(benchmark_latency, "LocalPredictor", Predictor)
    monkeypatch.setattr(letter_predictor, "LetterReadoutPredictor", Predictor)
    output = tmp_path / "evaluation" if kind == "accuracy" else tmp_path / "latency.json"
    report_path = output / "report.json" if kind == "accuracy" else output

    def run(extra_args=()):
        args = ["--run", "unused", "--suite", str(suite), "--out", str(output),
                "--device", "cpu", "--readout", readout, *extra_args]
        if kind == "accuracy":
            benchmark.main(args)
        else:
            benchmark_latency.main([*args, "--warmup", "1", "--repeats", "1"])
        return read_json(report_path)

    return SimpleNamespace(run=run, kind=kind, readout=readout, loaded=loaded, output=output)


@pytest.mark.parametrize("configured", [False, True], ids=["defaults", "configured"])
def test_reports_preserve_all_loading_options(local_report, monkeypatch, configured):
    expected = dict(DEFAULT_LOADING)
    if configured:
        for name, value in {
            "DTYPE": "bf16", "MERGE": "0", "ATTN": "eager", "LORA_SCALE": "0.5",
            "BASE_LOAD_PATH": "/node-local/private/base", "MERGE_BF16": "1",
            "COMPILE": "default", "DEVICE_MAP": "auto", "MAX_MEMORY_GIB": "8",
        }.items():
            monkeypatch.setenv("JEVANY_" + name, value)
        expected.update(
            dtype="torch.bfloat16", merge=False, attn="eager", lora_scale=0.5,
            base_load_path_used=True, merge_bf16=True, compile_mode="default",
            device_map="auto", max_memory_gib=8.0,
        )
        if local_report.readout == "native":
            monkeypatch.setenv("JEVANY_TEMPERATURE", "2")
            expected["temperature"] = 2.0
    elif local_report.kind == "latency":
        expected["dtype"] = "checkpoint"

    expected_options = LoadOptions.from_env()
    report = local_report.run()

    assert local_report.loaded == [expected_options]
    assert report["load_options"] == expected
    assert "base_load_path" not in report["load_options"]


@pytest.mark.parametrize("budget,expected", [
    (None, "capped"), ("capped", "capped"), (" CAPPED ", "capped"),
    ("full", "full"), (" FULL ", "full"),
])
def test_reports_preserve_normalized_media_budget(local_report, monkeypatch, budget, expected):
    if budget is not None:
        monkeypatch.setenv("JEVANY_MEDIA", budget)
    report = local_report.run()
    assert report["media_budget"] == expected


@pytest.mark.parametrize("budget", ["", "native"])
def test_invalid_media_budget_fails_before_loading(local_report, monkeypatch, budget):
    monkeypatch.setenv("JEVANY_MEDIA", budget)
    with pytest.raises(ValueError, match="JEVANY_MEDIA"):
        local_report.run()
    assert local_report.loaded == []
    assert not local_report.output.exists()


@pytest.mark.parametrize("local_report", [
    ("accuracy", "native"), ("latency", "native"),
], indirect=True)
def test_reports_preserve_requested_acceleration(local_report, monkeypatch):
    monkeypatch.setenv("JEVANY_CUDA_GRAPHS", "1")
    monkeypatch.setenv("JEVANY_CUDA_GRAPH_MAX_TOKENS", "512")
    monkeypatch.setenv("JEVANY_FUSED_KERNELS", "1")
    expected_options = LoadOptions.from_env()
    report = local_report.run()
    assert local_report.loaded == [expected_options]
    assert report["load_options"]["cuda_graphs"] is True
    assert report["load_options"]["cuda_graph_max_tokens"] == 512
    assert report["load_options"]["fused_kernels"] is True


@pytest.mark.parametrize("local_report", [("latency", "native")], indirect=True)
def test_latency_reports_cli_override_of_environment(local_report, monkeypatch):
    monkeypatch.setenv("JEVANY_CUDA_GRAPHS", "0")
    monkeypatch.setenv("JEVANY_CUDA_GRAPH_MAX_TOKENS", "invalid")
    report = local_report.run(["--cuda-graph-max-tokens", "1024"])
    assert report["load_options"]["cuda_graphs"] is True
    assert report["load_options"]["cuda_graph_max_tokens"] == 1024
    assert local_report.loaded[0].cuda_graphs is True
    assert local_report.loaded[0].cuda_graph_max_tokens == 1024
