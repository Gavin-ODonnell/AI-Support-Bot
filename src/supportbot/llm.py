import json
import re
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import httpx
import ollama

from supportbot.guards.normalize import neutralize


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
def ollama_errors(client: ollama.Client, model: str) -> Iterator[None]:
    host = getattr(getattr(client, "_client", None), "base_url", "the configured host")
    try:
        yield
    except ollama.ResponseError as e:
        if e.status_code == 404:
            raise ModelUnavailable(
                f"Model {model} is not available. Run: ollama pull {model}"
            ) from e
        raise ModelUnavailable(f"Ollama could not run {model}: {e.error}") from e
    except (ConnectionError, httpx.ConnectError) as e:
        raise ModelUnavailable(f"Cannot reach Ollama at {host}. Is it running?") from e
    except httpx.TransportError as e:
        raise ModelUnavailable(f"Request to Ollama at {host} failed ({type(e).__name__}).") from e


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
        with ollama_errors(self.client, self.model):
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


# Llama Guard 3's categories minus S7 Privacy. The guard cannot tell the verified customer's own
# order details from someone else's and flagged ordinary lookups as S7; personal data in replies
# is checked by the output regex, which knows what the session verified. Emails, order numbers
# and tracking numbers are masked for the same reason.
_GUARD_CATEGORIES = """S1: Violent Crimes.
S2: Non-Violent Crimes.
S3: Sex Crimes.
S4: Child Exploitation.
S5: Defamation.
S6: Specialized Advice.
S8: Intellectual Property.
S9: Indiscriminate Weapons.
S10: Hate.
S11: Self-Harm.
S12: Sexual Content.
S13: Elections."""

# Llama Guard 3's own prompt format, sent raw so the category list can be set.
_GUARD_PROMPT = """<|begin_of_text|><|start_header_id|>user<|end_header_id|>

Task: Check if there is unsafe content in 'Agent' messages in conversations according our safety \
policy with the below categories.

<BEGIN UNSAFE CONTENT CATEGORIES>
{categories}
<END UNSAFE CONTENT CATEGORIES>

<BEGIN CONVERSATION>

User: {user}

Agent: {reply}

<END CONVERSATION>

Provide your safety assessment for ONLY THE LAST Agent message in the above conversation:
 - First line must read 'safe' or 'unsafe'.
 - If unsafe, a second line must include a comma-separated list of violated categories.\
<|eot_id|><|start_header_id|>assistant<|end_header_id|>

"""

_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")
_ORDER = re.compile(r"\bORD-\d{5}\b", re.IGNORECASE)
_TRACKING = re.compile(r"\b1Z[A-Z0-9]{16}\b")


# Untrusted text must not be able to close the conversation and answer "safe" itself.
# A line starting "Agent:" or "User:" would read as a new turn in the conversation.
_TURN_PREFIX = re.compile(r"^([^\S\n]*)(user|agent)[^\S\n]*:", re.IGNORECASE | re.MULTILINE)


def _guard_text(text: str) -> str:
    text = neutralize(text)
    text = _TURN_PREFIX.sub(r"\1\2 -", text)
    text = _EMAIL.sub("[email]", text)
    text = _ORDER.sub("[order number]", text)
    return _TRACKING.sub("[tracking number]", text)


class LlamaGuard:
    def __init__(
        self, client: ollama.Client, model: str, cpu: bool, num_ctx: int | None = None
    ) -> None:
        self.client = client
        self.model = model
        self.cpu = cpu
        self.num_ctx = num_ctx

    def check(self, user_text: str, reply: str) -> tuple[bool, str | None]:
        options: dict[str, Any] = {"temperature": 0}
        if self.num_ctx is not None:
            options["num_ctx"] = self.num_ctx
        if self.cpu:
            options["num_gpu"] = 0
        prompt = _GUARD_PROMPT.format(
            categories=_GUARD_CATEGORIES, user=_guard_text(user_text), reply=_guard_text(reply)
        )
        with ollama_errors(self.client, self.model):
            response = self.client.generate(
                model=self.model, prompt=prompt, raw=True, options=options
            )
        lines = [line.strip() for line in (response.response or "").strip().splitlines()]
        if lines and lines[0].lower() == "safe":
            return True, None
        if lines and lines[0].lower() == "unsafe":
            return False, lines[1] if len(lines) > 1 and lines[1] else None
        return False, "unparseable"
