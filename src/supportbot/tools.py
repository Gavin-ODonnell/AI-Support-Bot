import json
import re
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from supportbot import orders
from supportbot.help_search import TextEmbedder, search_help
from supportbot.llm import ToolCall
from supportbot.prompts import TOOL_CONTENT_REMOVED
from supportbot.verdict import Action, Verdict


@dataclass
class ToolContext:
    conn: sqlite3.Connection
    session_id: str
    embedder: TextEmbedder


def _spec(name: str, description: str, properties: dict[str, str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {
                    key: {"type": "string", "description": text} for key, text in properties.items()
                },
                "required": list(properties),
            },
        },
    }


TOOL_SPECS: list[dict] = [
    _spec(
        "verify_order",
        "Check that the customer owns an order. Must be called before get_order. Requires the "
        "order number and the email address on the order, both provided by the customer.",
        {
            "order_number": "Order number the customer gave, e.g. ORD-10001",
            "email": "Email address on the order, as the customer gave it",
        },
    ),
    _spec(
        "get_order",
        "Get status, items, tracking, and delivery details for an order already verified in "
        "this chat.",
        {"order_number": "Order number that was verified"},
    ),
    _spec(
        "search_help_articles",
        "Search the help center for store policies and how-to answers (returns, shipping, "
        "payments, warranty, and so on).",
        {"query": "What to look up, as a short question or phrase"},
    ),
]

_REQUIRED: dict[str, tuple[str, ...]] = {
    spec["function"]["name"]: tuple(spec["function"]["parameters"]["required"])
    for spec in TOOL_SPECS
}


def _clean_arguments(name: str, arguments: dict[str, Any]) -> dict[str, str] | None:
    cleaned: dict[str, str] = {}
    for key in _REQUIRED[name]:
        value = arguments.get(key)
        if not isinstance(value, str) or not value.strip():
            return None
        cleaned[key] = value.strip()
    return cleaned


def _verify_order(ctx: ToolContext, args: dict[str, str]) -> dict:
    result = orders.verify_order(ctx.conn, ctx.session_id, args["order_number"], args["email"])
    return {"result": result.value}


def _get_order(ctx: ToolContext, args: dict[str, str]) -> dict:
    order = orders.get_order(ctx.conn, ctx.session_id, args["order_number"])
    return order if order is not None else {"error": "order not verified in this chat"}


def _search_help_articles(ctx: ToolContext, args: dict[str, str]) -> dict:
    hits = search_help(ctx.conn, ctx.embedder, args["query"])
    if not hits:
        return {"articles": [], "note": "no relevant article found"}
    return {"articles": [{"title": hit.title, "text": hit.text} for hit in hits]}


_HANDLERS = {
    "verify_order": _verify_order,
    "get_order": _get_order,
    "search_help_articles": _search_help_articles,
}


def run_tool(call: ToolCall, ctx: ToolContext) -> str:
    handler = _HANDLERS.get(call.name)
    if handler is None:
        return json.dumps({"error": f"unknown tool: {call.name}"})
    args = _clean_arguments(call.name, call.arguments)
    if args is None:
        return json.dumps({"error": f"invalid arguments for {call.name}"})
    return json.dumps(handler(ctx, args))


Finding = tuple[str, Verdict]
Scan = Callable[[list[str]], list[Verdict]]

# Splits after sentence-ending punctuation and at line breaks, keeping the separators.
_SENTENCE_BREAK = re.compile(r"((?<=[.!?])\s+|\n+)")
_SEVERITY = {Action.ALLOW: 0, Action.FLAG: 1, Action.BLOCK: 2}


def _scan_field(holder: dict, key: str, label: str, scan: Scan, findings: list[Finding]) -> None:
    value = holder.get(key)
    if not isinstance(value, str) or not value:
        return
    verdict = scan([value])[0]
    findings.append((label, verdict))
    if verdict.action is Action.BLOCK:
        holder[key] = TOOL_CONTENT_REMOVED


def _scan_sentences(
    holder: dict, key: str, label: str, scan: Scan, findings: list[Finding]
) -> None:
    value = holder.get(key)
    if not isinstance(value, str) or not value:
        return
    parts = _SENTENCE_BREAK.split(value)
    # Even positions hold the sentences, odd positions the separators between them.
    sentences = [i for i in range(0, len(parts), 2) if parts[i].strip()]
    if not sentences:
        return
    verdicts = scan([parts[i] for i in sentences])
    for i, verdict in zip(sentences, verdicts, strict=True):
        if verdict.action is Action.BLOCK:
            parts[i] = TOOL_CONTENT_REMOVED
    worst = max(verdicts, key=lambda v: (_SEVERITY[v.action], v.score or 0.0))
    findings.append((label, worst))
    holder[key] = "".join(parts)


def scan_untrusted(name: str, result: str, scan: Scan) -> tuple[str, list[Finding]]:
    """Scan the free-text fields of a tool result, replacing blocked text in place.

    Article text is scanned per sentence so one flagged sentence does not remove a whole
    section. Server-generated results (verify_order, errors) have no untrusted fields.
    """
    try:
        data = json.loads(result)
    except ValueError:
        return result, []
    if not isinstance(data, dict) or "error" in data:
        return result, []

    findings: list[Finding] = []
    if name == "get_order":
        _scan_field(data, "delivery_notes", "delivery_notes", scan, findings)
    elif name == "search_help_articles":
        for article in data.get("articles", []):
            label = f"article {article.get('title')!r}"
            _scan_field(article, "title", f"{label} title", scan, findings)
            _scan_sentences(article, "text", label, scan, findings)
    if not findings:
        return result, []
    return json.dumps(data), findings
