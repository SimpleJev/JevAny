"""The public compatibility check includes training, reload and HTTP serving."""
import json

import pytest
import torch

from scripts.smoke_backbone import main, prepare_fixture
from test_backbones import make_base
from test_multimodal_backbones import make_vision_base


def test_mixed_fixture_evaluates_media_and_text_rows(tmp_path):
    fixture = tmp_path / "fixture"
    prepare_fixture(fixture, "image", mixed_text=True)
    training = (fixture / "train.jsonl").read_text().splitlines()
    for split in ("calibration", "development"):
        rows = [json.loads(line) for line in (fixture / f"{split}.jsonl").read_text().splitlines()]
        assert len(training) == 8
        assert len(rows) == 16
        assert len({row["_meta"]["id"] for row in rows}) == 16
        assert sum(bool(row.get("media")) for row in rows) == 12
        assert sum(not row.get("media") for row in rows) == 4
        for original, reversed_row in zip(rows[:8], rows[8:]):
            left, right = original["questions"]["color"], reversed_row["questions"]["color"]
            assert list(left["criteria"]) == list(reversed(right["criteria"]))
            assert left["label"] == right["label"]
            assert original.get("media") == reversed_row.get("media")


@pytest.mark.parametrize("family,legacy", [("llama", False), ("llama", True), ("gemma4_unified", False)])
def test_sft_rlcr_and_serving_smoke(tmp_path, family, legacy):
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        torch.manual_seed(17)
        base = tmp_path / "base"
        if family == "llama":
            make_base(base, family, legacy=legacy)
        else:
            make_vision_base(base, family)
        args = ["--base", str(base), "--device", "cpu", "--lr", "0.001", "--head-lr", "0.001"]
        if family == "llama":
            args += ["--dtype", "fp32"]
        if family != "llama":
            args += ["--media", "image"]
        main(args + ["--steps", "12", "--out", str(tmp_path / "sft")])
        main(args + ["--steps", "2", "--out", str(tmp_path / "rlcr"), "--rlcr",
                     "--init-from", str(tmp_path / "sft/checkpoint")])
        for stage in ("sft", "rlcr"):
            report = json.loads((tmp_path / stage / "smoke.json").read_text())
            config = json.loads((tmp_path / stage / "checkpoint/training_config.json").read_text())
            assert config["args"]["allow_eval_overlap"] is True
            assert report["passed"]
            assert report["objective"] == stage
            assert report["training_dtype"] == "fp32"
            assert report["weights_dtype"] == "fp32"
            assert report["decision_mode"] == "pointer"
            if legacy:
                assert report["token_schema"] == "explicit"
            assert report["lora_updated"]
            assert report["serving"]["passed"]
            assert report["serving"]["invalid_requests_rejected"]
    finally:
        torch.set_num_threads(previous)


def test_direct_token_train_reload_and_serving_smoke(tmp_path):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        torch.manual_seed(17)
        base = tmp_path / "base"
        make_base(base, "llama")
        tokenizer = AutoTokenizer.from_pretrained(base)
        # The public direct-token contract needs 255 single-token verbalizers.
        tokenizer.add_tokens([chr(index) for index in range(33, 512) if chr(index).isprintable()])
        model = AutoModelForCausalLM.from_pretrained(base)
        model.resize_token_embeddings(len(tokenizer), mean_resizing=False)
        model.save_pretrained(base)
        tokenizer.save_pretrained(base)
        main(["--base", str(base), "--device", "cpu", "--decision-mode", "lm_token",
              "--weights-dtype", "fp32", "--steps", "12", "--lr", "0.001",
              "--out", str(tmp_path / "direct")])
        report = json.loads((tmp_path / "direct/smoke.json").read_text())
        assert report["passed"]
        assert report["decision_mode"] == "lm_token"
        assert report["head_learning_rate"] == 0
        assert report["serving"]["python_http_answers_equal"]
    finally:
        torch.set_num_threads(previous)


@pytest.mark.parametrize("extra", [
    ["--steps", "0"], ["--rlcr"], ["--device", "cpu", "--dtype", "bf16"],
    ["--decision-mode", "lm_token", "--head-lr", "0.001"],
])
def test_invalid_smoke_arguments(tmp_path, extra):
    with pytest.raises(SystemExit):
        main(["--base", "unused", "--out", str(tmp_path), *extra])
