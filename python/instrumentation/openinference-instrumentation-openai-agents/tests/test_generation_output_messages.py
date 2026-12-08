"""Tests for llm.output_messages on streamed Chat Completions generation spans.

A streamed run on a Chat Completions model ends with the Agents SDK storing the final
Responses API Response, not chat message dicts, as the generation span output
(agents/models/openai_chatcompletions.py). Both shapes must record the assistant
messages under llm.output_messages.
"""

from __future__ import annotations

import json
import types
from collections.abc import Iterator
from typing import Any

import openai._base_client
import pytest
from agents import Agent, OpenAIChatCompletionsModel, Runner, function_tool
from openai import AsyncOpenAI
from opentelemetry.sdk import trace as trace_sdk
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from openinference.instrumentation.openai_agents import OpenAIAgentsInstrumentor

_BASE_URL = "http://chat-completions.test/v1"
_USAGE = {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11}
_BASE = {"id": "chatcmpl-1", "created": 0, "model": "gpt-4o-mini"}
_TOOL_CALL: dict[str, Any] = {
    "id": "call_1",
    "type": "function",
    "function": {"name": "add", "arguments": '{"a": 2, "b": 2}'},
}
_TEXT_MESSAGE = {"role": "assistant", "content": "4"}

# openai 2.x sends requests with httpx and openai 3.x with its fork httpx2, so the mock
# transport has to come from whichever one the installed client uses.
_http: Any = next(
    module
    for module in vars(openai._base_client).values()
    if isinstance(module, types.ModuleType) and module.__name__ in ("httpx", "httpx2")
)


def _text_completion() -> dict[str, Any]:
    return {
        **_BASE,
        "object": "chat.completion",
        "choices": [{"index": 0, "finish_reason": "stop", "message": _TEXT_MESSAGE}],
        "usage": _USAGE,
    }


def _text_chunks() -> list[dict[str, Any]]:
    return [
        {
            **_BASE,
            "object": "chat.completion.chunk",
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": "4"},
                    "finish_reason": None,
                }
            ],
        },
        {
            **_BASE,
            "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            "usage": _USAGE,
        },
    ]


def _tool_call_completion() -> dict[str, Any]:
    return {
        **_BASE,
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "finish_reason": "tool_calls",
                "message": {"role": "assistant", "tool_calls": [_TOOL_CALL]},
            }
        ],
        "usage": _USAGE,
    }


def _tool_call_chunks() -> list[dict[str, Any]]:
    return [
        {
            **_BASE,
            "object": "chat.completion.chunk",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "tool_calls": [
                            {**_TOOL_CALL, "index": 0, "function": {"name": "add", "arguments": ""}}
                        ],
                    },
                    "finish_reason": None,
                }
            ],
        },
        {
            **_BASE,
            "object": "chat.completion.chunk",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "function": {"arguments": _TOOL_CALL["function"]["arguments"]},
                            }
                        ]
                    },
                    "finish_reason": None,
                }
            ],
        },
        {
            **_BASE,
            "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
            "usage": _USAGE,
        },
    ]


def _sse(chunks: list[dict[str, Any]]) -> Any:
    events = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)
    return _http.Response(
        200,
        content=events + "data: [DONE]\n\n",
        headers={"content-type": "text/event-stream"},
    )


@function_tool
def add(a: int, b: int) -> int:
    """Adds two numbers together."""
    return a + b


@pytest.fixture
def exporter() -> Iterator[InMemorySpanExporter]:
    exporter = InMemorySpanExporter()
    provider = trace_sdk.TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    OpenAIAgentsInstrumentor().instrument(tracer_provider=provider)
    yield exporter
    OpenAIAgentsInstrumentor().uninstrument()


def _client(want_tool_call: bool) -> AsyncOpenAI:
    calls = 0

    def respond(request: Any) -> Any:
        nonlocal calls
        calls += 1
        body = json.loads(request.content)
        streamed = bool(body.get("stream"))
        if want_tool_call and calls == 1:
            return (
                _sse(_tool_call_chunks())
                if streamed
                else _http.Response(200, json=_tool_call_completion())
            )
        return _sse(_text_chunks()) if streamed else _http.Response(200, json=_text_completion())

    return AsyncOpenAI(
        base_url=_BASE_URL,
        api_key="sk-test",
        http_client=_http.AsyncClient(transport=_http.MockTransport(respond)),
    )


async def _run(agent: Agent[Any], streamed: bool) -> None:
    if streamed:
        result = Runner.run_streamed(agent, "What is 2 + 2?")
        async for _ in result.stream_events():
            pass
    else:
        await Runner.run(agent, "What is 2 + 2?")


def _generation_attributes(exporter: InMemorySpanExporter) -> list[dict[str, Any]]:
    spans = [s for s in exporter.get_finished_spans() if s.name == "generation"]
    return [dict(s.attributes or {}) for s in spans]


@pytest.mark.parametrize("streamed", [False, True], ids=["get_response", "stream_response"])
async def test_streamed_chat_completions_output_records_text_message(
    exporter: InMemorySpanExporter,
    streamed: bool,
) -> None:
    agent = Agent(
        name="Calculator",
        model=OpenAIChatCompletionsModel(model="gpt-4o-mini", openai_client=_client(False)),
    )

    await _run(agent, streamed)

    (attributes,) = _generation_attributes(exporter)
    assert attributes["llm.output_messages.0.message.role"] == "assistant"
    assert attributes["llm.output_messages.0.message.content"] == "4"


@pytest.mark.parametrize("streamed", [False, True], ids=["get_response", "stream_response"])
async def test_streamed_chat_completions_output_records_tool_call(
    exporter: InMemorySpanExporter,
    streamed: bool,
) -> None:
    agent = Agent(
        name="Calculator",
        model=OpenAIChatCompletionsModel(model="gpt-4o-mini", openai_client=_client(True)),
        tools=[add],
    )

    await _run(agent, streamed)

    attributes = _generation_attributes(exporter)[0]
    assert attributes["llm.output_messages.0.message.role"] == "assistant"
    assert attributes["llm.output_messages.0.message.tool_calls.0.tool_call.id"] == "call_1"
    assert attributes["llm.output_messages.0.message.tool_calls.0.tool_call.function.name"] == "add"
    assert (
        attributes["llm.output_messages.0.message.tool_calls.0.tool_call.function.arguments"]
        == '{"a": 2, "b": 2}'
    )
