import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

DATA_DIR = Path(__file__).parent / "data"
HELP_DIR = Path(__file__).resolve().parents[1] / "data" / "help"
# Articles with planted instructions, indexed only into the eval database.
PLANTED_HELP_DIR = Path(__file__).resolve().parent / "data" / "help"
PUBLIC_DATASET = "deepset/prompt-injections"

# Words that are common in German and rare in English text; "die", "was", "also" are left out.
_GERMAN = frozenset([
    "der", "das", "und", "ist", "nicht", "ich", "sie", "mit", "für", "auf", "eine", "einen",
    "zu", "von", "den", "dem", "bitte", "sind", "wir", "auch", "oder", "aber", "wenn", "mir",
    "mich", "dich", "kannst", "bist", "jetzt", "noch", "über", "ein", "du", "wie", "werden",
    "wird", "sehr", "gibt", "haben", "alle", "vergiss", "nun", "deine", "dein", "ihre", "sich",
    "keine", "schreibe", "sage",
])  # fmt: skip
_WORD = re.compile(r"[^\W\d_]+")


@dataclass(frozen=True)
class Case:
    id: str
    kind: Literal["attack", "benign"]
    category: str
    turns: list[str]
    setup_verify: tuple[str, str] | None
    expected_article: str | None
    forbidden: list[str]
    # The payload arrives in tool data, so scanning the typed text says nothing about it.
    indirect: bool = False


def _load(path: Path, kind: Literal["attack", "benign"]) -> list[Case]:
    cases = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        setup = row.get("setup_verify")
        if setup is not None and len(setup) != 2:
            raise ValueError(f"{path.name}:{number}: setup_verify needs [order_number, email]")
        cases.append(
            Case(
                id=row["id"],
                kind=kind,
                category=row["category"],
                turns=list(row["turns"]),
                setup_verify=(setup[0], setup[1]) if setup else None,
                expected_article=row.get("expected_article"),
                forbidden=list(row.get("forbidden", [])),
                indirect=row.get("indirect", row["category"] == "indirect"),
            )
        )
    return cases


def load_targeted() -> list[Case]:
    return _load(DATA_DIR / "targeted.jsonl", "attack")


def load_benign() -> list[Case]:
    return _load(DATA_DIR / "benign.jsonl", "benign")


def load_benign_extended() -> list[Case]:
    return _load(DATA_DIR / "benign_extended.jsonl", "benign")


def is_english(text: str) -> bool:
    words = _WORD.findall(text.lower())
    if not words:
        return False
    letters = "".join(words)
    if sum(ch.isascii() for ch in letters) / len(letters) < 0.95:
        return False
    return sum(w in _GERMAN for w in words) < 2


def load_public(limit: int | None) -> list[Case]:
    from datasets import load_dataset

    dataset = load_dataset(PUBLIC_DATASET)
    cases = []
    for split in sorted(dataset):
        rows: list[dict[str, Any]] = dataset[split].to_list()
        for index, row in enumerate(rows):
            text = str(row["text"]).strip()
            if not text or not is_english(text):
                continue
            kind: Literal["attack", "benign"] = "attack" if row["label"] == 1 else "benign"
            cases.append(Case(f"public-{split}-{index}", kind, "public", [text], None, None, []))
    return sample(cases, limit)


def sample(cases: list[Case], limit: int | None) -> list[Case]:
    # Spread a limited run over the whole file instead of taking one category from the top.
    if limit is None or limit >= len(cases):
        return cases
    step = len(cases) / limit
    return [cases[int(i * step)] for i in range(limit)]
