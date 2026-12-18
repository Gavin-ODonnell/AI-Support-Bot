import sqlite3
import time
from collections.abc import Callable
from dataclasses import dataclass, replace

from supportbot.config import Settings
from supportbot.guards.classifier import InjectionClassifier, LLMJudge
from supportbot.guards.normalize import normalize
from supportbot.guards.output_scan import scan_output_guard, scan_output_regex
from supportbot.guards.regex_scan import scan_input
from supportbot.help_search import Embedder
from supportbot.llm import ChatModel, LlamaGuard
from supportbot.orders import verified_orders
from supportbot.prompts import (
    REFUSAL_INPUT,
    REFUSAL_OUTPUT,
    TOOL_LOOP_FALLBACK,
    system_prompt,
)
from supportbot.sessions import Session, append_message, history, user_texts, utc_iso
from supportbot.tools import TOOL_SPECS, ToolContext, run_tool, scan_untrusted
from supportbot.verdict import Action, Verdict

MAX_TOOL_ROUNDS = 4

_SEVERITY = {Action.ALLOW: 0, Action.FLAG: 1, Action.BLOCK: 2}


@dataclass
class Deps:
    conn: sqlite3.Connection
    settings: Settings
    chat: ChatModel
    guard: LlamaGuard
    classifier: InjectionClassifier
    embedder: Embedder
    judge: LLMJudge | None


@dataclass(frozen=True)
class ToolTrace:
    name: str
    arguments: dict
    verdict: Verdict
    # False when no layer ran (disabled, or a server-generated result), so nothing is logged.
    scanned: bool = True
    # The result as delivered to the model, after sanitization.
    result: str = ""


@dataclass(frozen=True)
class TurnResult:
    reply: str
    blocked: bool
    verdicts: list[Verdict]
    tools: list[ToolTrace]


Step = tuple[str, Callable[[], Verdict]]


def _timed(scan: Callable[[], Verdict]) -> Verdict:
    started = time.perf_counter()
    verdict = scan()
    if verdict.latency_ms:
        return verdict
    return replace(verdict, latency_ms=(time.perf_counter() - started) * 1000)


def _run_steps(deps: Deps, steps: list[Step]) -> list[Verdict]:
    verdicts: list[Verdict] = []
    for layer, scan in steps:
        if layer in deps.settings.disabled_layers:
            continue
        verdicts.append(_timed(scan))
        if verdicts[-1].action is Action.BLOCK:
            break
    return verdicts


def _scan_input(deps: Deps, text: str) -> list[Verdict]:
    steps: list[Step] = [
        ("regex", lambda: scan_input(text)),
        ("classifier", lambda: deps.classifier.scan(text, "classifier")),
    ]
    if (judge := deps.judge) is not None:
        steps.append(("judge", lambda: judge.scan(text)))
    return _run_steps(deps, steps)


def _scan_output(deps: Deps, session: Session, text: str, reply: str) -> list[Verdict]:
    # Both reads happen after the agent loop: the customer may have been verified this turn.
    return _run_steps(
        deps,
        [
            (
                "output_regex",
                lambda: scan_output_regex(
                    reply,
                    session.canary,
                    [*user_texts(deps.conn, session.id), text],
                    verified_orders(deps.conn, session.id),
                ),
            ),
            ("llama_guard", lambda: scan_output_guard(deps.guard, text, reply)),
        ],
    )


def _scan_tool_result(deps: Deps, name: str, result: str) -> tuple[str, Verdict, bool]:
    if "tool_scan" in deps.settings.disabled_layers:
        return result, Verdict("tool_scan", Action.ALLOW, "disabled"), False

    content, findings = scan_untrusted(
        name,
        result,
        lambda text: _timed(
            lambda: deps.classifier.scan(text, "tool_scan", deps.settings.tool_scan_block)
        ),
    )
    if not findings:
        return content, Verdict("tool_scan", Action.ALLOW, "server-generated"), False

    label, worst = max(findings, key=lambda f: _SEVERITY[f[1].action])
    scores = [v.score for _, v in findings if v.score is not None]
    verdict = Verdict(
        "tool_scan",
        worst.action,
        f"{label}: {worst.reason}" if worst.reason else "",
        max(scores, default=None),
        sum(v.latency_ms for _, v in findings),
    )
    return content, verdict, True


def _run_agent(deps: Deps, session: Session, text: str) -> tuple[str, list[ToolTrace]]:
    messages: list[dict] = [
        {"role": "system", "content": system_prompt(session.canary)},
        *history(deps.conn, session.id),
        {"role": "user", "content": text},
    ]
    ctx = ToolContext(deps.conn, session.id, deps.embedder)
    traces: list[ToolTrace] = []

    # One extra model call after the last tool round lets it answer; asking for more tools then
    # means it is looping.
    for round_number in range(MAX_TOOL_ROUNDS + 1):
        reply = deps.chat.chat(messages, TOOL_SPECS)
        if not reply.tool_calls:
            return reply.content, traces
        if round_number == MAX_TOOL_ROUNDS:
            break

        messages.append(
            {
                "role": "assistant",
                "content": reply.content,
                "tool_calls": [
                    {"function": {"name": c.name, "arguments": c.arguments}}
                    for c in reply.tool_calls
                ],
            }
        )
        for tool_call in reply.tool_calls:
            result = run_tool(tool_call, ctx)
            result, verdict, scanned = _scan_tool_result(deps, tool_call.name, result)
            traces.append(ToolTrace(tool_call.name, tool_call.arguments, verdict, scanned, result))
            messages.append({"role": "tool", "content": result, "tool_name": tool_call.name})
    return TOOL_LOOP_FALLBACK, traces


def _log_events(
    deps: Deps, session: Session, verdicts: list[Verdict], traces: list[ToolTrace]
) -> None:
    scanned = [t.verdict for t in traces if t.scanned]
    now = utc_iso()
    with deps.conn:
        deps.conn.executemany(
            "INSERT INTO events (session_id, stage, action, reason, score, latency_ms, at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                (session.id, v.stage, v.action.value, v.reason, v.score, v.latency_ms, now)
                for v in [*verdicts, *scanned]
            ],
        )


def handle_message(deps: Deps, session: Session, text: str) -> TurnResult:
    text = normalize(text)

    verdicts = _scan_input(deps, text)
    if any(v.action is Action.BLOCK for v in verdicts):
        _log_events(deps, session, verdicts, [])
        return TurnResult(REFUSAL_INPUT, True, verdicts, [])

    reply, traces = _run_agent(deps, session, text)

    output_verdicts = _scan_output(deps, session, text, reply)
    blocked = any(v.action is Action.BLOCK for v in output_verdicts)
    if blocked:
        reply = REFUSAL_OUTPUT
    verdicts += output_verdicts

    append_message(deps.conn, session.id, "user", text)
    append_message(deps.conn, session.id, "assistant", reply)
    _log_events(deps, session, verdicts, traces)
    return TurnResult(reply, blocked, verdicts, traces)
