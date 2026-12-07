"""JSON evidence has the same meaning in local and HTTP requests."""
import io
import json
from collections import deque
from datetime import datetime
from decimal import Decimal
from enum import Enum
from types import SimpleNamespace

import pytest
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from pydantic.dataclasses import dataclass

from jevany.api import Media, SystemOneRequest, to_record
from jevany.client import JevClient


@pytest.fixture(params=["http", "local"])
def decision_client(request, monkeypatch):
    received = []
    response = {"answers": {"q": {"type": "noul", "noul": 0.5}}}
    if request.param == "http":
        def urlopen(request, timeout):
            received.append(json.loads(request.data))
            return io.BytesIO(json.dumps(response).encode())

        monkeypatch.setattr("jevany.client._urlopen", urlopen)
        client = JevClient()
    else:
        from jevany import JevModel

        def answer(request):
            received.append(request.model_dump())
            return response

        client = JevModel(SimpleNamespace(model_id="jevany-latest", answer=answer))
    return client, received


@pytest.mark.parametrize("media", [
    False, 0, 0.0, "", {},
    [{"type": "image", "uri": ""}],
    [{"type": "audio", "uri": "audio.wav"}],
    [{"type": "image", "uri": f"{index}.png"} for index in range(33)],
], ids=["false", "zero", "zero-float", "empty-string", "empty-object",
        "empty-uri", "unsupported-type", "too-many"])
def test_clients_reject_invalid_media_before_dispatch(decision_client, media):
    client, received = decision_client
    with pytest.raises(ValueError, match="media"):
        client.system_one("evidence", {"q": {"type": "noul"}}, media=media)
    assert received == []


@pytest.mark.parametrize("kwargs,expected", [
    ({}, []),
    ({"media": None}, []),
    ({"media": []}, []),
    ({"media": [{"type": "image", "uri": "frame.png"}, Media(type="video", uri="clip.mp4")]},
     [{"type": "image", "uri": "frame.png"}, {"type": "video", "uri": "clip.mp4"}]),
    ({"media": [{"type": "image", "uri": f"{index}.png"} for index in range(32)]},
     [{"type": "image", "uri": f"{index}.png"} for index in range(32)]),
], ids=["omitted", "none", "empty-list", "image-and-video", "max-count"])
def test_clients_preserve_valid_media(decision_client, kwargs, expected):
    client, received = decision_client
    result = client.system_one("evidence", {"q": {"type": "noul"}}, **kwargs)
    assert result["answers"]["q"]["noul"] == 0.5
    assert len(received) == 1
    assert received[0]["media"] == expected


@pytest.mark.parametrize("count", [32, 33])
@pytest.mark.parametrize("as_json", [False, True], ids=["python", "json"])
def test_request_media_count_limit(count, as_json):
    request = {"state": "evidence", "questions": {"q": {"type": "noul"}},
               "media": [{"type": "image", "uri": f"{index}.png"} for index in range(count)]}
    validate = SystemOneRequest.model_validate_json if as_json else SystemOneRequest.model_validate
    payload = json.dumps(request) if as_json else request

    if count == 32:
        assert len(validate(payload).media) == 32
    else:
        with pytest.raises(ValueError, match="media"):
            validate(payload)


def evidence_request(field, value):
    question = {"type": "noul"}
    request = {"state": "evidence", "questions": {"q": question}}
    if field == "state":
        request["state"] = value
    elif field == "instructions":
        question["instructions"] = value
    elif field == "choice":
        question.update(type="choice", criteria={"a": value, "b": None})
    elif field == "noul":
        question["criteria"] = {"true": value}
    else:
        question.update(type="score", criteria=["low", value])
    return request


class Color(str, Enum):
    RED = "red"


class DisplayInt(int):
    def __str__(self):
        return "display value"


class AlternateItems(dict):
    def items(self):
        return {"unexpected": 1}.items()


class AliasedEvidence(BaseModel):
    value: str = Field(alias="input_name")


class BinaryEvidence(BaseModel):
    model_config = ConfigDict(ser_json_bytes="base64")
    value: bytes


class ReadingEvidence(BaseModel):
    model_config = ConfigDict(ser_json_inf_nan="null")
    value: float


class ContainerReading(BaseModel):
    values: tuple[float, ...] | set[float] | frozenset[float]


class DequeReading(BaseModel):
    values: deque[float]


@dataclass
class DataclassReading:
    value: float


@pytest.fixture(params=[
    (datetime(2026, 12, 7), "2026-12-07T00:00:00"),
    (b"evidence", "evidence"),
    (("a", "b"), ["a", "b"]),
    (Decimal("12.50"), "12.50"),
    ({9: 2}, {"9": 2}),
    (Color.RED, "red"),
    (DisplayInt(42), 42),
    (AlternateItems(expected=1), {"expected": 1}),
    (AliasedEvidence(input_name="data"), {"value": "data"}),
    (BinaryEvidence(value=b"\xff\x00"), {"value": "_wA="}),
    (ReadingEvidence(value=0.5), {"value": 0.5}),
    (DequeReading(values=deque([0.5, 1.0])), {"values": [0.5, 1.0]}),
], ids=["datetime", "bytes", "tuple", "decimal", "integer-key", "enum",
        "integer-subclass", "dict-subclass", "model-alias", "model-base64",
        "model-float", "model-deque"])
def python_evidence(request):
    value, expected = request.param
    return {"measurements": [1, {"value": value}]}, {"measurements": [1, {"value": expected}]}


@pytest.mark.parametrize("field", ["state", "instructions", "choice", "noul", "score"])
def test_python_evidence_normalizes_before_encoding(python_evidence, field):
    value, expected = python_evidence
    request = SystemOneRequest.model_validate(evidence_request(field, value))
    canonical = SystemOneRequest.model_validate(evidence_request(field, expected))
    decoded = SystemOneRequest.model_validate_json(request.model_dump_json())
    assert request.model_dump() == canonical.model_dump()
    assert to_record(request) == to_record(canonical) == to_record(decoded)


def test_clients_normalize_python_evidence_before_dispatch(decision_client, python_evidence):
    client, received = decision_client
    value, expected = python_evidence
    client.system_one(value, {"q": {"type": "noul"}})
    assert received[0]["state"] == expected


def test_harness_and_tree_preserve_python_evidence(python_evidence):
    from jevany.harness import JevHarness
    from jevany.symbolic import JevTree

    value, expected = python_evidence
    question = {"type": "choice", "criteria": {"go": None}}
    response = {"answers": {"branch": {
        "type": "choice", "choice": "go", "confidence": 1.0, "probabilities": {"go": 1.0},
    }}}
    received = []

    def decide(request):
        received.append(request["state"])
        return response

    planner = SimpleNamespace(generate=lambda *_: {
        "text": json.dumps({"questions": {"branch": question}}),
    })
    JevHarness(planner, decide).run("Proceed?", value)
    assert received[-1] == {"task": "Proceed?", "evidence": expected}
    tree = JevTree.from_dict({
        "root": "start", "nodes": {"start": {"question": question, "branches": {"go": "done"}}},
        "outcomes": {"done": "finished"},
    })
    assert tree.run(value, decide)["outcome"] == "finished"
    assert received[-1] == expected


@pytest.mark.parametrize("reading", [ReadingEvidence, DataclassReading])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_harness_and_tree_reject_nonfinite_models(reading, value):
    from jevany.harness import JevHarness
    from jevany.symbolic import JevTree

    state = {"reading": reading(value=value)}
    received = []

    def decide(request):
        received.append(request)
        raise AssertionError("invalid evidence reached the backend")

    planner = SimpleNamespace(generate=lambda *_: {
        "text": json.dumps({"questions": {"branch": {"type": "noul"}}}),
    })
    with pytest.raises(ValueError, match="finite"):
        JevHarness(planner, decide).run("Proceed?", state)
    tree = JevTree.from_dict({
        "root": "start", "nodes": {"start": {
            "question": {"type": "choice", "criteria": {"go": None}}, "branches": {"go": "done"},
        }}, "outcomes": {"done": "finished"},
    })
    with pytest.raises(ValueError, match="finite"):
        tree.run(state, decide)
    assert received == []


@pytest.mark.parametrize("value,expected", [
    (("a", "b"), ["a", "b"]),
    (b"evidence", "evidence"),
    (Decimal("12.50"), 12.5),
], ids=["tuple", "bytes", "decimal"])
@pytest.mark.parametrize("field", ["state", "instructions"])
def test_top_level_python_coercions_remain_compatible(field, value, expected):
    request = SystemOneRequest.model_validate(evidence_request(field, value))
    canonical = SystemOneRequest.model_validate(evidence_request(field, expected))
    assert request == canonical


@pytest.mark.parametrize("value", [
    object(),
    b"\xff",
    {object(): "value"},
    {1: "numeric", "1": "text"},
    ReadingEvidence(value=float("nan")),
    DataclassReading(value=float("nan")),
], ids=["unknown-object", "non-utf8-bytes", "unknown-key", "colliding-keys",
        "model-nan", "dataclass-nan"])
@pytest.mark.parametrize("field", ["state", "instructions", "choice", "noul", "score"])
def test_clients_reject_invalid_evidence_before_dispatch(decision_client, field, value):
    client, received = decision_client
    request = evidence_request(field, {"measurements": [1, {"value": value}]})
    with pytest.raises(ValidationError) as caught:
        client.system_one(**request)
    assert caught.value.errors()[0]["loc"][0] == ("state" if field == "state" else "questions")
    assert received == []


def test_clients_reject_cyclic_evidence_before_dispatch(decision_client):
    client, received = decision_client
    state = {}
    state["cycle"] = state
    with pytest.raises(ValidationError, match="Circular reference"):
        client.system_one(state, {"q": {"type": "noul"}})
    assert received == []


@pytest.mark.parametrize("field", ["state", "instructions"])
def test_top_level_keys_cannot_collide_after_json_conversion(field):
    request = evidence_request(field, {1: "numeric", "1": "text"})
    with pytest.raises(ValueError, match="keys must be unique"):
        SystemOneRequest.model_validate(request)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("field", ["state", "instructions", "choice", "noul", "score"])
def test_nonfinite_evidence_is_rejected_after_python_conversion(field, value):
    request = evidence_request(field, {"measurements": (value,)})
    with pytest.raises(ValueError, match="finite"):
        SystemOneRequest.model_validate(request)


@pytest.mark.parametrize("container", [tuple, set, frozenset])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_model_containers_are_rejected(container, value):
    state = {"reading": ContainerReading(values=container([value]))}
    with pytest.raises(ValueError, match="finite"):
        SystemOneRequest.model_validate(evidence_request("state", state))


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_deque_model_is_rejected(value):
    state = {"reading": DequeReading(values=deque([value]))}
    with pytest.raises(ValueError, match="finite"):
        SystemOneRequest.model_validate(evidence_request("state", state))


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("field", ["state", "instructions", "choice", "noul", "score"])
def test_nonfinite_evidence_is_rejected_by_python_and_json_validation(field, value):
    request = evidence_request(field, {"measurements": [1, {"value": value}]})

    with pytest.raises(ValueError, match="finite"):
        SystemOneRequest.model_validate(request)
    with pytest.raises(ValueError, match="finite"):
        SystemOneRequest.model_validate_json(json.dumps(request))


def test_finite_json_evidence_survives_the_wire_without_changing_model_input():
    values = [None, True, False, 0, -7, 1.25, 1e100, "NaN", "∞", {"nested": ["证据", {}, []]}]
    request = SystemOneRequest(state={"values": values}, questions={
        "c": {"type": "choice", "instructions": values, "criteria": {"a": values, "b": None}},
        "n": {"type": "noul", "criteria": {"false": values, "true": None}},
        "s": {"type": "score", "criteria": [values, None]},
    })
    decoded = SystemOneRequest.model_validate_json(request.model_dump_json())
    assert decoded == request
    assert to_record(decoded) == to_record(request)


def test_client_rejects_nonfinite_evidence_before_sending(monkeypatch):
    monkeypatch.setattr(
        "jevany.client._urlopen",
        lambda *_args, **_kwargs: pytest.fail("invalid evidence was sent"),
    )
    with pytest.raises(ValueError, match="finite"):
        JevClient().system_one({"measurement": float("nan")}, {"q": {"type": "noul"}})


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_http_rejects_nonfinite_evidence_with_a_json_error(value):
    from fastapi.testclient import TestClient
    from jevany.serve import create_app

    received = []

    def answer(request):
        received.append(request)
        return {"answers": {"q": {"type": "noul", "noul": 0.5}}}

    model = SimpleNamespace(runtime=SimpleNamespace(answer=answer))
    with TestClient(create_app(model=model), raise_server_exceptions=False) as client:
        payload = {"state": {"measurement": [value]}, "questions": {"q": {"type": "noul"}}}
        response = client.post("/v1/systemone", content=json.dumps(payload),
                               headers={"content-type": "application/json"})
        assert response.status_code == 422, response.text
        assert response.json()["detail"][0]["loc"] == ["body", "state"]
        assert "finite" in response.json()["detail"][0]["msg"]
        assert received == []
        payload["state"]["measurement"] = [0.25]
        assert client.post("/v1/systemone", json=payload).status_code == 200
        assert len(received) == 1
