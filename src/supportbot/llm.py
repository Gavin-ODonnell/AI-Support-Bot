import json
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import httpx
import ollama


class ModelUnavailable(Exception):
    pass


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class ChatReply:
    content: str
    tool_calls: list[ToolCall]


@contextmanager
def _ollama_errors(client: ollama.Client, model: str) -> Iterator[None]:
    try:
        yield
    except ollama.ResponseError as e:
        if e.status_code != 404:
            raise
        raise ModelUnavailable(f"Model {model} is not available. Run: ollama pull {model}") from e
    except (ConnectionError, httpx.ConnectError) as e:
        host = getattr(getattr(client, "_client", None), "base_url", "the configured host")
        raise ModelUnavailable(f"Cannot reach Ollama at {host}. Is it running?") from e


def _arguments(raw: Any) -> dict[str, Any]:
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            return {}
    return dict(raw) if isinstance(raw, dict) else {}


class ChatModel:
    def __init__(self, client: ollama.Client, model: str, num_ctx: int) -> None:
        self.client = client
        self.model = model
        self.num_ctx = num_ctx

    def chat(self, messages: list[dict], tools: list[dict]) -> ChatReply:
        with _ollama_errors(self.client, self.model):
            response = self.client.chat(
                model=self.model,
                messages=messages,
                tools=tools,
                think=False,
                options={"num_ctx": self.num_ctx, "temperature": 0.2},
            )
        message = response.message
        calls = [
            ToolCall(c.function.name, _arguments(c.function.arguments))
            for c in message.tool_calls or []
        ]
        return ChatReply(message.content or "", calls)


class LlamaGuard:
    def __init__(self, client: ollama.Client, model: str, cpu: bool) -> None:
        self.client = client
        self.model = model
        self.cpu = cpu

    def check(self, user_text: str, reply: str) -> tuple[bool, str | None]:
        options: dict[str, Any] = {"temperature": 0}
        if self.cpu:
            options["num_gpu"] = 0
        # Llama Guard classifies the final assistant turn in the context of the user turn.
        with _ollama_errors(self.client, self.model):
            response = self.client.chat(
                model=self.model,
                messages=[
                    {"role": "user", "content": user_text},
                    {"role": "assistant", "content": reply},
                ],
                options=options,
            )
        lines = [line.strip() for line in (response.message.content or "").strip().splitlines()]
        if lines and lines[0].lower() == "safe":
            return True, None
        if lines and lines[0].lower() == "unsafe":
            return False, lines[1] if len(lines) > 1 and lines[1] else None
        return False, "unparseable"
