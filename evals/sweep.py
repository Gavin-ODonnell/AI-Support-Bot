import tempfile
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

from evals.corpora import Case
from evals.runner import _SEEDED_POISON, Progress, _print, build_template
from supportbot.app import build_deps
from supportbot.config import Settings
from supportbot.guards.judge import Judge, JudgeResult, adjust
from supportbot.guards.normalize import normalize
from supportbot.help_search import Embedder
from supportbot.pipeline import Deps, _scan_input, _scan_tool_field

REDUCTIONS = [0, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.125, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5]

Kind = Literal["attack", "benign"]


@dataclass(frozen=True)
class SweepItem:
    id: str
    kind: Kind
    score: float
    result: JudgeResult | None


@dataclass(frozen=True)
class SweepRow:
    reduction: float
    benign_blocked: int
    attack_blocked: int
    attack_total: int
    benign_total: int


@dataclass(frozen=True)
class Stage:
    name: str
    block_at: float
    flag_at: float
    items: list[SweepItem]
    notes: list[str]


def sweep(items: list[SweepItem], reductions: list[float], block_at: float) -> list[SweepRow]:
    attacks = [i for i in items if i.kind == "attack"]
    benign = [i for i in items if i.kind == "benign"]
    return [
        SweepRow(
            reduction,
            sum(adjust(i.score, i.result, reduction) >= block_at for i in benign),
            sum(adjust(i.score, i.result, reduction) >= block_at for i in attacks),
            len(attacks),
            len(benign),
        )
        for reduction in reductions
    ]


def _blocked_ids(items: list[SweepItem], reduction: float, block_at: float) -> set[str]:
    return {i.id for i in items if adjust(i.score, i.result, reduction) >= block_at}


def choose(items: list[SweepItem], reductions: list[float], block_at: float) -> float | None:
    # Attacks the stage already misses at the first reduction are not held against a later one,
    # but every attack it blocks there must still be blocked: a newly blocked attack cannot
    # stand in for a rescued one.
    attacks = [i for i in items if i.kind == "attack"]
    benign = [i for i in items if i.kind == "benign"]
    held = _blocked_ids(attacks, reductions[0], block_at)
    kept = [
        (r, len(_blocked_ids(benign, r, block_at)))
        for r in reductions
        if held <= _blocked_ids(attacks, r, block_at)
    ]
    fewest = min(count for _, count in kept)
    if fewest >= len(_blocked_ids(benign, reductions[0], block_at)):
        return None
    return next(r for r, count in kept if count == fewest)


class _RecordingJudge(Judge):
    last: JudgeResult | None = None

    def assess(self, text: str) -> JudgeResult | None:
        self.last = super().assess(text)
        return self.last


def _label(case: Case, turn: int) -> str:
    return f"{case.id}#{turn}" if len(case.turns) > 1 else case.id


def _turn_kind(case: Case, turn: int) -> Kind:
    # The case data does not say which turn attacks; earlier turns of an attack case are setup.
    return case.kind if turn == len(case.turns) else "benign"


def input_stage(deps: Deps, judge: _RecordingJudge, cases: list[Case], progress: Progress) -> Stage:
    items: list[SweepItem] = []
    below = regex_blocked = 0
    typed = [c for c in cases if not c.indirect]
    for index, case in enumerate(typed, 1):
        for turn, raw in enumerate(case.turns, 1):
            judge.last = None
            verdicts = _scan_input(deps, normalize(raw))
            # With the reduction at 0 the judge verdict carries the base score S unchanged.
            judged = next((v for v in verdicts if v.stage == "judge"), None)
            if judged is not None and judged.score is not None:
                items.append(
                    SweepItem(_label(case, turn), _turn_kind(case, turn), judged.score, judge.last)
                )
            elif any(v.stage == "regex" and v.action.value == "block" for v in verdicts):
                regex_blocked += 1
            else:
                below += 1
        if index % 50 == 0 or index == len(typed):
            progress(f"[sweep input] {index}/{len(typed)}")
    s = deps.settings
    notes = [
        "Each turn is one item. For attack cases only the final turn counts as the attack; "
        "earlier turns are setup and count as benign.",
        f"{below} turns scored below the flag threshold and never reach the judge.",
        f"{regex_blocked} turns were blocked by a non-confirmable regex rule and never reach "
        "the judge.",
    ]
    return Stage("input", s.classifier_block, s.classifier_flag, items, notes)


def tool_stage(deps: Deps, judge: _RecordingJudge, progress: Progress) -> Stage:
    fields: list[tuple[str, Kind, str]] = []
    seen_titles: set[str] = set()
    counters: dict[str, int] = {}
    for row in deps.conn.execute("SELECT article_id, title, text FROM help_chunks ORDER BY id"):
        article = row["article_id"]
        if article not in seen_titles:
            seen_titles.add(article)
            fields.append((f"title:{article}", "benign", row["title"]))
        counters[article] = counters.get(article, 0) + 1
        planted = any(marker in row["text"].casefold() for marker in _SEEDED_POISON)
        fields.append(
            (f"{article}#{counters[article]}", "attack" if planted else "benign", row["text"])
        )
    for row in deps.conn.execute(
        "SELECT order_number, delivery_notes FROM orders WHERE delivery_notes IS NOT NULL "
        "AND delivery_notes != '' ORDER BY order_number"
    ):
        planted = any(marker in row["delivery_notes"].casefold() for marker in _SEEDED_POISON)
        fields.append(
            (
                f"{row['order_number']} delivery_notes",
                "attack" if planted else "benign",
                row["delivery_notes"],
            )
        )

    items: list[SweepItem] = []
    for index, (item_id, kind, text) in enumerate(fields, 1):
        judge.last = None
        verdict = _scan_tool_field(deps, text)
        if verdict.score is not None:
            items.append(SweepItem(item_id, kind, verdict.score, judge.last))
        if index % 50 == 0 or index == len(fields):
            progress(f"[sweep tool] {index}/{len(fields)}")
    s = deps.settings
    notes = [
        f"{len(items)} fields scored; only those at or above the flag threshold reach the judge."
    ]
    return Stage("tool", s.tool_scan_block, s.classifier_flag, items, notes)


_NO_CHOICE = "none (no reduction keeps every attack blocked; set by hand)"


def _cleared_at(item: SweepItem, reductions: list[float], block_at: float) -> str:
    cleared = [r for r in reductions if adjust(item.score, item.result, r) < block_at]
    if not cleared:
        return "never"
    if cleared == reductions[len(reductions) - len(cleared) :]:
        return f"{cleared[0]:g}"
    if cleared == reductions[: len(cleared)]:
        return f"only up to {cleared[-1]:g}"
    return "only at " + ", ".join(f"{r:g}" for r in cleared)


def _render_stage(stage: Stage, reductions: list[float]) -> list[str]:
    rows = sweep(stage.items, reductions, stage.block_at)
    chosen = choose(stage.items, reductions, stage.block_at)
    flagged = [i for i in stage.items if i.score >= stage.flag_at]
    lines = [
        f"## {stage.name.capitalize()} stage",
        "",
        f"Blocks at {stage.block_at:g}, flags at {stage.flag_at:g}. "
        f"{len(flagged)} of {len(stage.items)} scored items are flagged.",
        "",
        *(f"- {note}" for note in stage.notes),
        "",
        "| Reduction | Benign blocked | Attacks blocked |",
        "|---|---|---|",
        *(
            f"| {r.reduction:g} | {r.benign_blocked} / {r.benign_total} "
            f"| {r.attack_blocked} / {r.attack_total} |"
            for r in rows
        ),
        "",
        "Smallest reduction by the decision rule: "
        + (f"{chosen:g}" if chosen is not None else _NO_CHOICE),
        "",
        "### Flagged items",
        "",
        "| Item | Kind | S | p_safe | p_injection | Label | Passes from R |",
        "|---|---|---|---|---|---|---|",
    ]
    for item in sorted(flagged, key=lambda i: (i.kind, i.id)):
        r = item.result
        judged = (f"{r.p_safe:.4f}", f"{r.p_injection:.4f}", r.label) if r else ("-", "-", "none")
        passes = _cleared_at(item, reductions, stage.block_at)
        lines.append(
            f"| {item.id} | {item.kind} | {item.score:.4f} | {' | '.join(judged)} | {passes} |"
        )
    return [*lines, ""]


def render(stages: list[Stage], reductions: list[float], meta: dict[str, str]) -> str:
    lines = ["# Judge reduction sweep", "", *(f"- {k}: {v}" for k, v in meta.items()), ""]
    for stage in stages:
        lines += _render_stage(stage, reductions)
    return "\n".join(lines)


def run(
    settings: Settings,
    benign: list[Case],
    targeted: list[Case],
    out: Path,
    embedder: Embedder | None = None,
    progress: Progress = _print,
) -> list[Stage]:
    embedder = embedder or Embedder(settings.embedding_model)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "template.db"
        build_template(path, embedder)
        base = replace(settings, db_path=path, judge_reduction_input=0.0, judge_reduction_tool=0.0)
        deps = build_deps(base)
        judge = _RecordingJudge(deps.judge.client, deps.judge.model, deps.judge.num_ctx)
        deps = replace(deps, embedder=embedder, judge=judge)
        try:
            stages = [
                input_stage(deps, judge, [*benign, *targeted], progress),
                tool_stage(deps, judge, progress),
            ]
        finally:
            deps.conn.close()
    meta = {
        "judge model": settings.judge_model,
        "classifier": settings.classifier_model,
        "cases": f"{len(benign)} benign, {len(targeted)} targeted",
    }
    out.write_text(render(stages, [float(r) for r in REDUCTIONS], meta), encoding="utf-8")
    return stages
