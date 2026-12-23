"""A direct AI provider (ULTRON_PROVIDER): signatures, retries, clear errors."""

import json

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from ultron.server import assistant_tools, ultron_brain

GOOGLE = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
SIGNED = {"google": {"thought_signature": "abc"}}


def _call(**extra):
    fn = {"name": "get_weather", "arguments": '{"location": "Pune"}'}
    return {"index": 0, "id": "c1", "type": "function", "function": fn, **extra}


def _delta(delta) -> httpx.Response:
    line = "data: " + json.dumps({"choices": [{"delta": delta}]})
    return httpx.Response(200, text=f"{line}\n\ndata: [DONE]\n")


@pytest.fixture
def cloud(monkeypatch):
    """Answers each request with the next of `replies`. `local` is the local model's
    answer: a text, or the error it fails with. `start.slept` lists the waits."""

    def start(replies, url="https://ai.test/v1/chat/completions", key="k", local=None):
        sent = []
        start.slept = []

        def handler(request):
            if request.url.path.endswith("/api/chat"):
                if isinstance(local, int):
                    return httpx.Response(local)
                if local is None:
                    raise httpx.ConnectError("no local model")
                line = json.dumps({"message": {"content": local}, "done": True})
                return httpx.Response(200, text=line)
            sent.append(json.loads(request.content)["messages"])
            reply = replies.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return httpx.Response(reply) if isinstance(reply, int) else _delta(reply)

        def stream(method, url, timeout=None, **kw):
            client = httpx.Client(transport=httpx.MockTransport(handler))
            return client.stream(method, url, **kw)

        monkeypatch.setattr(ultron_brain.httpx, "stream", stream)
        monkeypatch.setattr(ultron_brain.time, "sleep", start.slept.append)
        monkeypatch.setattr(ultron_brain, "_prefetch", lambda *a: None)
        monkeypatch.setattr(ultron_brain, "_run_tool", lambda *a: "sunny")
        headers = {"Authorization": f"Bearer {key}"}
        monkeypatch.setattr(ultron_brain, "_endpoint", lambda m: (url, headers, m))
        return sent

    return start


def _ask() -> str:
    app = FastAPI()
    app.include_router(ultron_brain.ultron_router)
    body = {
        "conversation_id": "t-provider",
        "messages": [{"role": "user", "content": "how does the sky look"}],
    }
    client = TestClient(app, base_url="http://127.0.0.1:8000")
    return client.post("/v1/ultron/reply/stream", json=body).text.strip()


def test_geminis_signature_goes_back_with_its_tool_call(cloud):
    """Without it Gemini 3 answers 400, so every answer that used a tool failed."""
    sent = cloud(
        [{"tool_calls": [_call(extra_content=SIGNED)]}, {"content": "Sunny."}], GOOGLE
    )
    assert _ask() == "Sunny."
    calls = [m["tool_calls"] for m in sent[1] if m.get("tool_calls")]
    assert [c[0]["extra_content"] for c in calls] == [SIGNED]


def test_a_call_from_another_model_gets_googles_stand_in():
    talk = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "tool_calls": [_call(extra_content=SIGNED), _call()]},
    ]
    plain = ultron_brain._unsigned(talk)
    first, second = ultron_brain._signed(GOOGLE, plain)[1]["tool_calls"]
    assert first["extra_content"] == ultron_brain._NO_SIGNATURE
    assert "extra_content" not in second  # only the first call carries it
    assert talk[1]["tool_calls"][0]["extra_content"] == SIGNED  # not changed in place


def test_other_providers_get_no_signature():
    talk = [{"role": "assistant", "tool_calls": [_call()]}]
    assert ultron_brain._signed("https://api.openai.com/v1/chat", talk) == talk


@pytest.mark.parametrize("failure", [503, 500, httpx.ReadError("reset")])
@pytest.mark.parametrize("local", [None, 404])  # Ollama is off, or lacks the model
def test_a_busy_provider_is_asked_again_when_nothing_else_answers(
    cloud, failure, local
):
    sent = cloud([failure, failure, {"content": "Hello."}], local=local)
    assert _ask() == "Hello." and len(sent) == 3
    assert cloud.slept == [1, 2]


def test_a_working_local_model_answers_without_waiting(cloud):
    sent = cloud([503], local="Hello from here.")
    assert _ask() == "Hello from here."
    assert len(sent) == 1 and cloud.slept == []


def test_a_brain_model_of_its_own_falls_back_without_waiting(cloud, monkeypatch):
    """Its own model, the provider's default, the local one: each asked once."""
    ask = ultron_brain._chat_stream
    monkeypatch.setattr(
        ultron_brain,
        "_chat_stream",
        lambda messages, own_browser=True, model="mine", *a, **kw: ask(
            messages, own_browser, model, *a, **kw
        ),
    )
    sent = cloud([503, 503], local="Hello from here.")
    assert _ask() == "Hello from here."
    assert len(sent) == 2 and cloud.slept == []


@pytest.mark.parametrize("key", ["k", ""])
def test_omniroute_is_never_retried_here(cloud, key):
    """It retries by itself, also when OMNIROUTE_API_KEY is set."""
    sent = cloud([503], f"{ultron_brain.OMNIROUTE}/v1/chat/completions", key)
    _ask()
    assert len(sent) == 1 and cloud.slept == []


@pytest.mark.parametrize(
    "replies, key, said",
    [
        ([503] * 3, "k", "overloaded"),
        ([429], "k", "usage limit"),
        ([401], "k", "didn't accept the key"),
        ([401], "", "key is missing"),
        ([400], "k", "can't reach my AI brain"),
    ],
)
def test_without_a_brain_it_says_why(cloud, replies, key, said):
    sent = cloud(list(replies), key=key)
    assert said in _ask() and len(sent) == len(replies)  # only a busy one is retried


def test_shut_down_and_sleep_are_offered_as_different_choices():
    """A small model put the PC to sleep when asked to turn it off."""
    tools = {t["function"]["name"]: t["function"] for t in assistant_tools.TOOLS}
    action = tools["power"]["parameters"]["properties"]["action"]
    assert action["enum"] == ["sleep", "restart", "shut down"]
    assert "never 'sleep'" in tools["power"]["description"]
