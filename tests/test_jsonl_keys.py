"""JSONL readers must not silently discard repeated object fields."""
import json

import pytest

from jevany.cli import main
from jevany.data import load_records
from jevany.datasets.convert import convert_jsonl
from jevany.suite import digest, read_jsonl, write_json


@pytest.mark.parametrize("reader", ["custom", "raw", "media"])
@pytest.mark.parametrize("content", [
    '{"state":"north","state":"south","questions":{"q":{"type":"noul","label":true}}}',
    '{"state":[{"note":"first","note":"last"}],"questions":{"q":{"type":"noul","label":true}}}',
    '{"state":"evidence","questions":{"q":{"type":"noul","label":false},"q":{"type":"noul","label":true}}}',
    '{"state":"evidence","questions":{"q":{"type":"choice","criteria":{"a":"first","a":"last","b":"other"},"label":"a"}}}',
    '{"state":"evidence","questions":{"q":{"type":"noul","label":false,"label":true}}}',
    r'{"state":"evidence","questions":{"q":{"type":"noul","label":true}},"_meta":{"id":"first","\u0069d":"last"}}',
], ids=["state", "nested-evidence", "question-id", "option-key", "label", "escaped-metadata-key"])
def test_jsonl_readers_reject_duplicate_keys_with_physical_line(tmp_path, reader, content):
    path = tmp_path / "records.jsonl"
    first = {"state": "first\u2028second", "questions": {"q": {"type": "noul", "label": True}}}
    body = json.dumps(first, ensure_ascii=False) + "\n\n" + content + "\n"
    path.write_text(body, encoding="utf-8", newline="\r\n")

    with pytest.raises(ValueError, match="JSON object keys must be unique") as error:
        if reader == "custom":
            load_records(path)
        else:
            read_jsonl(path, resolve_media_paths=reader == "media")

    assert f"{path}:3:" in str(error.value)
    assert path.read_text(encoding="utf-8") == body


@pytest.mark.parametrize("content", [
    '{"question":"Choose","options":["north","south"],"answer":"A","answer":"B"}',
    '{"question":{"stem":"first","stem":"last"},"options":["north","south"],"answer":"A"}',
    r'{"question":"Choose","options":["north","south"],"answer":"A","\u0061nswer":"B"}',
], ids=["answer", "nested-question", "escaped-answer-key"])
def test_converter_rejects_duplicate_keys_before_creating_output(tmp_path, content):
    path, output = tmp_path / "input.jsonl", tmp_path / "converted"
    body = "\n" + content + "\n"
    path.write_text(body, encoding="utf-8")

    with pytest.raises(ValueError, match="JSON object keys must be unique") as error:
        convert_jsonl(path, output, source="fixture", revision="v1", split="train")

    assert f"{path}:2:" in str(error.value)
    assert not output.exists()
    assert path.read_text(encoding="utf-8") == body


@pytest.mark.parametrize("command", ["validate", "check-suite", "convert"])
def test_duplicate_keys_are_reported_by_cli_without_traceback(tmp_path, capsys, command):
    path = tmp_path / "train.jsonl"
    content = '{"state":"north","state":"south","questions":{"q":{"type":"noul","label":true}}}'
    if command == "convert":
        content = '{"question":"Choose","options":["north","south"],"answer":"A","answer":"B"}'
    path.write_text("\n" + content + "\n", encoding="utf-8")
    if command == "check-suite":
        write_json(tmp_path / "manifest.json", {
            "files": {path.name: {"sha256": digest(path), "records": 1}},
            "trainable_sources": ["fixture"],
        })
    args = ["data", command, str(tmp_path if command == "check-suite" else path)]
    output = tmp_path / "converted"
    if command == "convert":
        args += ["--out", str(output), "--source", "fixture", "--revision", "v1", "--split", "train"]

    with pytest.raises(SystemExit) as error:
        main(args)

    assert error.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert f"{path}:2:" in captured.err
    assert "JSON object keys must be unique" in captured.err
    assert "Traceback" not in captured.err
    assert not output.exists()


@pytest.mark.parametrize("reader", ["custom", "raw", "media"])
def test_distinct_objects_may_reuse_keys_and_preserve_order(tmp_path, reader):
    row = {
        "state": [{"note": "first"}, {"note": "second"}],
        "questions": {
            name: {"type": "choice", "criteria": {"z": "same", "a": "same"}, "label": "z"}
            for name in ("second", "first")
        },
    }
    path = tmp_path / "records.jsonl"
    body = json.dumps(row) + "\n"
    path.write_text(body, encoding="utf-8")

    if reader == "custom":
        result = load_records(path)[0]
    else:
        result = read_jsonl(path, resolve_media_paths=reader == "media")[0]

    assert result["state"] == row["state"]
    assert list(result["questions"]) == ["second", "first"]
    for question in result["questions"].values():
        assert list(question["criteria"]) == ["z", "a"]
        assert question["label"] == "z"
    assert path.read_text(encoding="utf-8") == body
