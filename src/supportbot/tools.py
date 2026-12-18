import json
import sqlite3
from dataclasses import dataclass
from typing import Any

from supportbot import orders
from supportbot.help_search import TextEmbedder, search_help
from supportbot.llm import ToolCall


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
