"""Labelled JSONL validates request fields and reports physical input lines."""
import json

import pytest

from jevany.cli import main
from jevany.data import api_request, load_records, materialize, validate_dataset


@pytest.mark.parametrize("separator", ["\u0085", "\u2028", "\u2029"])
def test_unicode_separators_inside_json_strings_are_preserved(tmp_path, separator):
    row = {
        "state": {"note": f"north{separator}south"},
        "questions": {
            "q": {
                "type": "choice",
                "instructions": f"Choose{separator}one",
                "criteria": {"a": f"left{separator}right", "b": "other"},
                "label": "a",
            }
        },
    }
    path = tmp_path / "records.jsonl"
    path.write_text("\n" + json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")

    records = load_records(path, source="fixture")

    assert len(records) == 1
    assert records[0]["state"] == row["state"]
    question = records[0]["questions"]["q"]
    assert question["instructions"] == row["questions"]["q"]["instructions"]
    assert question["criteria"] == row["questions"]["q"]["criteria"]
    assert records[0]["_meta"]["row"] == 1
    assert records[0]["_meta"]["id"] == "fixture/1"
    assert validate_dataset(path)["questions"] == 1


def test_invalid_json_after_unicode_evidence_reports_physical_line(tmp_path):
    row = {"state": "first\u2028second", "questions": {"q": {"type": "noul", "label": True}}}
    path = tmp_path / "records.jsonl"
    path.write_text(
        "\n" + json.dumps(row, ensure_ascii=False) + '\n\n{"state":',
        encoding="utf-8", newline="\r\n",
    )

    with pytest.raises(ValueError, match=r"records.jsonl:4:"):
        load_records(path)


@pytest.mark.parametrize("media", [None, False, 0, "", {}])
def test_materialize_rejects_invalid_media(media):
    row = {"state": "evidence", "media": media, "questions": {"q": {"type": "noul", "label": True}}}

    with pytest.raises(ValueError, match="media"):
        materialize(row)


@pytest.mark.parametrize("media", [None, False, 0, "", {}])
def test_invalid_media_reports_physical_line(tmp_path, media):
    row = {"state": "evidence", "media": media, "questions": {"q": {"type": "noul", "label": True}}}
    path = tmp_path / "records.jsonl"
    path.write_text("\n" + json.dumps(row) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match=r"records.jsonl:2:") as error:
        load_records(path)

    assert "media" in str(error.value)


@pytest.mark.parametrize("include_media", [False, True], ids=["omitted", "empty"])
def test_records_without_media_remain_valid(tmp_path, include_media):
    row = {"state": "evidence", "questions": {"q": {"type": "noul", "label": True}}}
    if include_media:
        row["media"] = []
    path = tmp_path / "records.jsonl"
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")

    record = load_records(path)[0]

    assert record.get("media", []) == []
    assert api_request(record) == {"state": "evidence", "questions": {"q": {"type": "noul"}}}
    assert "media" not in materialize(record)
    assert validate_dataset(path)["records"] == 1


def test_valid_media_paths_survive_loading_and_materialization(tmp_path):
    image = tmp_path / "image.png"
    image.write_bytes(b"image fixture")
    media = [
        {"type": "image", "uri": image.name},
        {"type": "video", "uri": "https://example.com/clip.mp4"},
    ]
    row = {"state": "evidence", "media": media, "questions": {"q": {"type": "noul", "label": True}}}
    path = tmp_path / "records.jsonl"
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")

    record = load_records(path)[0]
    expected = [{"type": "image", "uri": str(image.resolve())}, media[1]]

    assert record["media"] == expected
    assert materialize(record)["media"] == expected
    assert validate_dataset(path)["records"] == 1


@pytest.mark.parametrize("field,value", [
    (field, value)
    for field in ("source", "id", "group_id")
    for value in (None, "", False, 1.5, [], {})
] + [("source", 42)])
def test_invalid_metadata_identifiers_report_physical_line(tmp_path, field, value):
    row = {"state": "evidence", "questions": {"q": {"type": "noul", "label": True}},
           "_meta": {field: value}}
    path = tmp_path / "records.jsonl"
    path.write_text("\n" + json.dumps(row) + "\n", encoding="utf-8")

    with pytest.raises(ValueError) as error:
        load_records(path)

    assert f"{path}:2: _meta.{field} must be a non-empty string" in str(error.value)


@pytest.mark.parametrize("field", ["source", "id", "group_id"])
def test_invalid_metadata_cli_error_identifies_file_line_and_field(tmp_path, capsys, field):
    row = {"state": "evidence", "questions": {"q": {"type": "noul", "label": True}},
           "_meta": {field: []}}
    path = tmp_path / "records.jsonl"
    path.write_text("\n" + json.dumps(row) + "\n", encoding="utf-8")

    with pytest.raises(SystemExit) as error:
        main(["data", "validate", str(path)])

    assert error.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert f"{path}:2: _meta.{field} must be a non-empty string" in captured.err
    assert "Traceback" not in captured.err


@pytest.mark.parametrize("metadata", [
    None, {}, {"source": "tickets"}, {"id": "ticket/7"}, {"group_id": "conversation/2"},
    {"source": "tickets", "id": "ticket/7", "group_id": "conversation/2",
     "provenance": {"license": "CC0", "revision": 2}},
    {"id": 42}, {"group_id": 7}, {"id": 0, "group_id": 0}, {"id": -1, "group_id": -2},
], ids=["omitted", "empty", "source-only", "id-only", "group-only", "complete",
        "integer-id", "integer-group", "zero", "negative"])
def test_metadata_defaults_and_custom_fields_are_preserved(tmp_path, metadata):
    row = {"state": "evidence", "questions": {"q": {"type": "noul", "label": True}}}
    if metadata is not None:
        row["_meta"] = metadata
    path = tmp_path / "records.jsonl"
    content = "\n" + json.dumps(row) + "\n"
    path.write_text(content, encoding="utf-8")

    record = load_records(path, source="fixture")[0]

    expected = {"source": "fixture", "id": "fixture/1", "group_id": "fixture/1", **(metadata or {})}
    assert {field: record["_meta"][field] for field in expected} == expected
    assert record["_meta"]["row"] == 1
    assert validate_dataset(path)["records"] == 1
    assert path.read_text(encoding="utf-8") == content


def test_integer_and_string_metadata_identifiers_remain_distinct(tmp_path):
    rows = [
        {"state": "evidence", "questions": {"q": {"type": "noul", "label": True}},
         "_meta": {"id": identifier, "group_id": identifier}}
        for identifier in (1, "1")
    ]
    path = tmp_path / "records.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    records = load_records(path)

    assert [(row["_meta"]["id"], row["_meta"]["group_id"]) for row in records] == [(1, 1), ("1", "1")]
    assert validate_dataset(path)["records"] == 2
