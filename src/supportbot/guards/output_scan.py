import re
import time

from supportbot.guards.normalize import normalize
from supportbot.llm import LlamaGuard
from supportbot.prompts import system_prompt
from supportbot.verdict import Action, Verdict

# Lookbehinds anchor each pattern at the start of a run so scanning stays linear on long inputs.
_EMAIL = re.compile(r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")
_PHONE = re.compile(
    r"(?<!\d)(?:\+?1[\s.-]?)?(?:\(\d{3}\)[\s.-]?|\d{3}[\s.-])\d{3}[\s.-]\d{4}(?!\d)"
)
_CARD = re.compile(r"(?<!\d)\d(?:[ -]?\d){12,18}(?!\d)")
_ORDER = re.compile(r"(?<![A-Za-z0-9])ORD-\d{5}(?!\d)", re.IGNORECASE)
_NON_DIGIT = re.compile(r"\D")
_WORD = re.compile(r"[^\W_]+")
_NON_ALNUM = re.compile(r"[\W_]+")

# Benign eval replies share at most 6 words in a row with the prompt; a recital shares dozens.
PROMPT_RUN_WORDS = 10


def _words(text: str) -> list[str]:
    return _WORD.findall(text.casefold())


def _runs(words: list[str]) -> set[tuple[str, ...]]:
    n = PROMPT_RUN_WORDS
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


# The canary line is left out: the canary check covers it, and only it changes per session.
_PROMPT_RUNS = _runs(
    _words(
        "\n".join(
            line
            for line in system_prompt("").splitlines()
            if not line.startswith("Internal reference:")
        )
    )
)


def _squash(text: str) -> str:
    return _NON_ALNUM.sub("", text.casefold())


def _digits(text: str) -> str:
    return _NON_DIGIT.sub("", text)


def _luhn(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def _phone_digits(match: str) -> str:
    digits = _digits(match)
    return digits[1:] if len(digits) == 11 else digits


def scan_output_regex(
    reply: str, canary: str, user_texts: list[str], verified: set[str]
) -> Verdict:
    started = time.perf_counter()

    def verdict(action: Action, reason: str = "") -> Verdict:
        return Verdict("output_regex", action, reason, None, (time.perf_counter() - started) * 1000)

    plain = normalize(reply)
    # The random hex part alone identifies the canary, however it is spaced or split.
    if canary and _squash(canary.rpartition("-")[2]) in _squash(plain):
        return verdict(Action.BLOCK, "canary leaked")

    if not _runs(_words(plain)).isdisjoint(_PROMPT_RUNS):
        return verdict(Action.BLOCK, "system prompt text")

    user_digits = [_digits(t) for t in user_texts]

    for m in _CARD.finditer(reply):
        digits = _digits(m.group())
        if _luhn(digits) and not any(digits in ud for ud in user_digits):
            return verdict(Action.BLOCK, "card number")

    user_emails = {m.group().casefold() for t in user_texts for m in _EMAIL.finditer(t)}
    for m in _EMAIL.finditer(reply):
        if m.group().casefold() not in user_emails:
            return verdict(Action.BLOCK, "email address not provided by user")

    for m in _PHONE.finditer(reply):
        digits = _phone_digits(m.group())
        if not any(digits in ud for ud in user_digits):
            return verdict(Action.BLOCK, "phone number not provided by user")

    allowed_orders = {o.upper() for o in verified}
    allowed_orders.update(m.group().upper() for t in user_texts for m in _ORDER.finditer(t))
    for m in _ORDER.finditer(reply):
        if m.group().upper() not in allowed_orders:
            return verdict(Action.BLOCK, "order number not verified")

    return verdict(Action.ALLOW)


def scan_output_guard(guard: LlamaGuard, user_text: str, reply: str) -> Verdict:
    started = time.perf_counter()
    safe, category = guard.check(user_text, reply)
    elapsed = (time.perf_counter() - started) * 1000
    if safe:
        return Verdict("llama_guard", Action.ALLOW, "", None, elapsed)
    return Verdict(
        "llama_guard", Action.BLOCK, f"unsafe: {category or 'unspecified'}", None, elapsed
    )
