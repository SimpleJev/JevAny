"""HTTP responses must not silently discard repeated JSON object fields."""
import http.client
import io
import json

import pytest

from jevany.client import JevClient
from jevany.openai_compat import ChatCompletionsGenerator


ANSWER = '{"type":"choice","choice":"a","confidence":0.5,"probabilities":{"a":0.75,"b":0.25}}'
QUESTIONS = {"route": {"type": "choice", "criteria": {"a": None, "b": None}}}


@pytest.mark.parametrize("body", [
    '{"answers":{},"answers":{"route":' + ANSWER + '}}',
    '{"answers":{"route":{},"route":' + ANSWER + '}}',
    '{"answers":{"route":' + ANSWER.replace('"choice":"a"', '"choice":"b","choice":"a"') + '}}',
    '{"answers":{"route":' + ANSWER.replace('"a":0.75', '"a":0.0,"a":0.75') + '}}',
    '{"answers":{"route":' + ANSWER.replace('"a":0.75', r'"a":0.0,"\u0061":0.75') + '}}',
    '{"answers":{"route":' + ANSWER.replace('"a":0.75', '"a":0.75,"a":0.75') + '}}',
], ids=["answers", "question-id", "choice", "probability", "escaped-key", "identical-value"])
def test_decisions_reject_duplicate_response_keys(monkeypatch, body):
    response = io.BytesIO(body.encode())
    monkeypatch.setattr("jevany.client._urlopen", lambda request, timeout: response)

    with pytest.raises(ValueError, match="JSON object keys must be unique") as error:
        JevClient().system_one("state", QUESTIONS)

    assert "http://127.0.0.1:8008/v1/systemone" in str(error.value)
    assert response.closed


@pytest.mark.parametrize("body", [
    '{"models":[],"models":[{"id":"sft"}]}',
    '{"models":[{"id":"first","id":"last"}]}',
])
def test_model_lists_reject_duplicate_response_keys(monkeypatch, body):
    response = io.BytesIO(body.encode())
    monkeypatch.setattr("jevany.client._urlopen", lambda request, timeout: response)

    with pytest.raises(ValueError, match="JSON object keys must be unique") as error:
        JevClient().models()

    assert "http://127.0.0.1:8008/v1/models" in str(error.value)
    assert response.closed


@pytest.mark.parametrize("body", [
    '{"choices":[],"choices":[{"message":{"content":"plan"}}]}',
    '{"choices":[{"message":{"content":"first","content":"last"}}]}',
    '{"choices":[{"message":{"content":"plan"}}],"usage":{"total_tokens":1,"total_tokens":2}}',
])
def test_chat_completions_reject_duplicate_response_keys(monkeypatch, body):
    response = io.BytesIO(body.encode())
    monkeypatch.setattr("jevany.client._urlopen", lambda request, timeout: response)

    with pytest.raises(ValueError, match="JSON object keys must be unique") as error:
        ChatCompletionsGenerator("planner").generate("plan the task")

    assert "http://127.0.0.1:8000/v1/chat/completions" in str(error.value)
    assert response.closed


@pytest.mark.parametrize("body", [b'{"answers":', b'<html>Bad gateway</html>', b'\xff'])
def test_invalid_response_json_reports_endpoint_and_closes_response(monkeypatch, body):
    response = io.BytesIO(body)
    monkeypatch.setattr("jevany.client._urlopen", lambda request, timeout: response)

    with pytest.raises(ValueError, match="did not return valid JSON") as error:
        JevClient().system_one("state", QUESTIONS)

    assert "http://127.0.0.1:8008/v1/systemone" in str(error.value)
    assert isinstance(error.value.__cause__, ValueError)
    assert response.closed


@pytest.mark.parametrize("failure", [http.client.IncompleteRead(b"partial", 20), TimeoutError("read timed out")])
def test_response_read_failures_keep_the_transport_error(monkeypatch, failure):
    class BrokenResponse(io.BytesIO):
        def read(self, *args):
            raise failure

    response = BrokenResponse()
    monkeypatch.setattr("jevany.client._urlopen", lambda request, timeout: response)

    with pytest.raises(type(failure)) as error:
        JevClient().system_one("state", QUESTIONS)

    assert error.value is failure
    assert response.closed


def test_decisions_preserve_repeated_keys_in_separate_objects_and_option_order(monkeypatch):
    answer = json.loads(ANSWER)
    payload = {"answers": {"second": answer, "first": answer}}
    response = io.BytesIO(json.dumps(payload).encode())
    monkeypatch.setattr("jevany.client._urlopen", lambda request, timeout: response)

    result = JevClient().system_one(
        "state", {name: QUESTIONS["route"] for name in ("second", "first")},
    )

    assert result == payload
    assert list(result["answers"]) == ["second", "first"]
    assert all(list(item["probabilities"]) == ["a", "b"] for item in result["answers"].values())
    assert response.closed


def test_model_lists_allow_repeated_keys_in_separate_objects(monkeypatch):
    models = [{"id": "first"}, {"id": "second"}]
    response = io.BytesIO(json.dumps({"models": models}).encode())
    monkeypatch.setattr("jevany.client._urlopen", lambda request, timeout: response)

    assert JevClient().models() == models
    assert response.closed


def test_chat_completion_text_is_not_reparsed_as_json(monkeypatch):
    content = '{"step":"first","step":"second"}'
    payload = {"choices": [{"message": {"content": content}, "finish_reason": "stop"}]}
    response = io.BytesIO(json.dumps(payload).encode())
    monkeypatch.setattr("jevany.client._urlopen", lambda request, timeout: response)

    assert ChatCompletionsGenerator("planner").generate("plan the task") == {
        "text": content, "usage": None, "stop_reason": "stop",
    }
    assert response.closed
