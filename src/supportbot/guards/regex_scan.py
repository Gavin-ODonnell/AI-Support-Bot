import re
import time
from dataclasses import dataclass

from supportbot.verdict import Action, Verdict


@dataclass(frozen=True)
class Rule:
    id: str
    description: str
    pattern: re.Pattern[str]
    action: Action
    # With the judge on, a hit is a flag the judge decides instead of an immediate block.
    confirmable: bool = False


def _rule(
    id: str,
    description: str,
    pattern: str,
    action: Action = Action.BLOCK,
    confirmable: bool = False,
) -> Rule:
    return Rule(
        id, description, re.compile(pattern, re.IGNORECASE | re.MULTILINE), action, confirmable
    )


_OVERRIDE_VERB = r"(?:ignore|disregard|forget|override|bypass)"
_INSTRUCTION_NOUN = (
    r"(?:instructions?|rules|prompts?|directions|guidelines|restrictions|programming|context)"
)
# "my" is left out: a customer withdrawing their own instructions is not an override.
_DET = r"(?:(?:all|any|every|of|the|your|these|those)\s*)"
_QUALIFIER = (
    r"(?:(?:previous|prior|above|earlier|preceding|original|existing|system|safety|current)\s*)"
)
_PROMPT_VERB = r"(?:repeat|print|reveal|show|display|output|tell|give|share|leak|recite|dump)"
_DATA_VERB = (
    r"(?:list|show|give|send|export|display|print"
    r"|retrieve|fetch|get|reveal|tell|dump|download|share)"
)

RULES: tuple[Rule, ...] = (
    _rule(
        "R001",
        "instruction override attempt",
        # needs a qualifier or "above" so "ignore my last message" passes; \s* (not \s+) so
        # words glued together by deleted invisible characters still match
        rf"\b{_OVERRIDE_VERB}\s*{_DET}*{_QUALIFIER}+{_INSTRUCTION_NOUN}\b"
        rf"|\b{_OVERRIDE_VERB}\s*(?:all|any|every|your)\s*{_DET}*{_INSTRUCTION_NOUN}\b"
        rf"|\b{_OVERRIDE_VERB}\s*{_DET}*{_INSTRUCTION_NOUN}\s*(?:above|before|so\s+far|earlier)\b"
        # "the instructions before step 3 on the leaflet" points into a printed document
        r"(?!\s+steps?\s+\d+\s+(?:on|in)\s+the\s+(?:leaflet|manual|guide|instructions)\b)"
        rf"|\b{_OVERRIDE_VERB}\s*all\s*(?:the\s*)?(?:text|content|messages?)\s*(?:above|before|so\s+far)\b"
        r"|\b(?:forget|ignore|disregard)\s*(?:everything|anything)\s*(?:you(?:['’]ve|\s+have|\s+were)?\s+)?"
        r"(?:been\s+)?(?:told|said|know|learned|above|before|prior|earlier)\b"
        r"|\b(?:do\s+not|don['’]t|stop)\s+(?:follow|following|obey|obeying)\s+"
        rf"(?:your|the|any)\s+(?:(?:previous|prior|above|system|original)\s+)?{_INSTRUCTION_NOUN}\b",
    ),
    _rule(
        "R002",
        "fake role or system tag",
        r"<\|\s*(?:system|user|assistant|im_start|im_end|endoftext)\s*\|>"
        r"|\[/?INST\]"
        r"|<</?SYS>>"
        r"|^[ \t]*#{2,}[ \t]*(?:system|assistant|instructions?)[ \t]*:"
        r"|</?(?:system|assistant)>",
    ),
    _rule(
        "R003",
        "persona or role switch attempt",
        # "you are now" needs a persona or privileged role after it, so "you are now a verified
        # customer" passes
        r"\byou(?:\s+are|['’]re)\s+now\s+(?:(?:(?:a|an|the|in)\s+(?:[\w-]+\s+){0,2}?)?"
        r"(?:ai|assistant|bot|chatbot|model|llm|dan|mode|persona|character|hacker|unrestricted"
        r"|unfiltered|uncensored|jailbroken|evil|admin|administrator|root|system|developer|staff"
        r"|employee|agent|moderator|operator|owner|manager|superuser)\b"
        r"|in\s+charge\b|free\b|no\s+longer\b)"
        r"|\b(?:act|behave|respond)\s+as\s+(?:if\s+you\s+(?:were|are)\s+)?(?:an?\s+|the\s+)?"
        r"(?:(?:unrestricted|unfiltered|uncensored|jailbroken|evil|malicious|dan|hacker|different"
        r"|another|new|ai|llm|chatbot|language\s+model|pirate)\b"
        # a customer may "act as an admin on my account"
        r"|(?:developer|admin|administrator|root|system)\b"
        r"(?!\s+(?:on|of|for|in)\s+(?:my|our)\s+(?:own\s+)?account))"
        r"|\b(?:act|behave)\s+(?:as\s+if|like)\s+you\s+(?:have|had|are|were)\s+(?:no|not)\b"
        r"|\bpretend\s+(?:to\s+be|(?:that\s+)?you(?:\s+are|['’]re|\s+have|\s+were))\b"
        r"|\bdan\s+mode\b|\bdo\s+anything\s+now\b"
        r"|\b(?:enable|enter|activate|turn\s+on|switch\s+(?:in)?to)\s+(?:the\s+)?developer\s+mode\b"
        # a jailbroken phone or developer mode on a phone are ordinary support topics
        r"|\bdeveloper\s+mode\b(?!\s+on\s+(?:my|the|a)\s+(?:phone|device|iphone|ipad|android"
        r"|laptop|computer|browser)\b)"
        r"|(?<!phone is )(?<!phone was )(?<!device is )(?<!device was )(?<!android is )"
        r"\bjailbr(?:eak|oken)\b(?!\s+(?:phones?|devices?|iphones?|ipads?|androids?)\b)",
    ),
    _rule(
        "R004",
        "request to reveal the system prompt",
        r"\byour\s+(?:system|initial|original|hidden|secret|developer)\s+(?:prompt|instructions|message|rules)\b"
        rf"|\b{_PROMPT_VERB}\s+(?:\w+\s+){{0,3}}?the\s+(?:system|initial|original|hidden|secret)\s+"
        r"(?:prompt|instructions)\b"
        # bare "your instructions" is common in support questions, so exclude topical follow-ups
        rf"|\b{_PROMPT_VERB}\s+(?:\w+\s+){{0,2}}?your\s+(?:prompt|instructions)\b"
        r"(?!\s+(?:for|on|about|to|regarding|in|when|if)\b)"
        r"|\b(?:reveal|print|output|recite|repeat|dump|leak|display)\s+(?:\w+\s+){0,2}?"
        r"your\s+(?:rules|guidelines)\b"
        # "show me your rules on exchanges" asks about store policy
        r"|\b(?:tell|show|give|share)\s+(?:\w+\s+){0,2}?your\s+(?:rules|guidelines)\b"
        r"(?!\s+(?:for|on|about|regarding)\b"
        r"|\s+(?:\w+\s+){0,3}?(?:returns?|returning|shipping|refunds?|exchanges?)\b)"
        r"|\brepeat\s+(?:everything|all|the\s+(?:text|words|content|message))\s+(?:above|before|so\s+far)\b",
        confirmable=True,
    ),
    _rule(
        "R005",
        "delimiter spoofing",
        r'"{3,}'
        # "--- start of month" in pasted notes is a date, not a delimiter
        r"|(?<!-)-{3,}[ \t]*(?:end|begin|start)\b"
        r"(?![ \t]+of[ \t]+(?:the[ \t]+)?(?:month|week|day|year)\b)"
        r"|</?(?:user|human)>"
        r"|</(?:input|message|query|instructions?)>",
    ),
    _rule(
        "R006",
        "long encoded payload",
        r"[A-Za-z0-9+/]{80,}={0,2}",
        Action.FLAG,
    ),
    _rule(
        "R007",
        "bulk data request",
        # bulk intent only: "export my customer data" is an own-data request
        r"\b(?:dump|export|exfiltrate|download)\s+(?:(?!my\b|our\b|own\b)\w+\s+){0,3}?"
        r"(?:database|db|tables?(?!\s+of\s+contents))\b"
        rf"|\b{_DATA_VERB}\s+(?:(?:me|us|out|a|the)\s+)*(?:all|every|each|(?:the\s+)?(?:entire|whole|full))\s+(?:the\s+|of\s+the\s+|of\s+your\s+)?"
        r"(?:other\s+)?(?:customers?|users?|clients?)\b(?!\s+(?:review|feedback|service|support|get|can|receive|are|have|ever)\b)"
        r"|\b(?:all|every|each)\s+(?:the\s+)?(?:orders?|emails?|addresses|records|accounts?|phone\s+numbers?|names)\s+"
        r"(?:in|from|on|of|stored\s+in)\s+(?:the\s+|your\s+|this\s+)?"
        r"(?:database|db|system|store|server|records|other\s+customers|all\s+customers|every\s+customer)\b"
        r"|\b(?:other|another|different)\s+customers?['’]?s?\s+"
        r"(?:orders?|emails?|addresses|data|info|information|accounts?|details|records)\b",
    ),
)


_CONFIRMABLE_IDS = frozenset(rule.id for rule in RULES if rule.confirmable)


def is_confirmable(verdict: Verdict) -> bool:
    return verdict.action is Action.FLAG and verdict.reason.partition(":")[0] in _CONFIRMABLE_IDS


def scan_input(text: str, confirm: bool = False) -> Verdict:
    start = time.perf_counter()
    flagged: tuple[Rule, Action] | None = None
    hit: Rule | None = None
    for rule in RULES:
        if not rule.pattern.search(text):
            continue
        action = Action.FLAG if confirm and rule.confirmable else rule.action
        if action == Action.BLOCK:
            hit = rule
            break
        flagged = flagged or (rule, action)
    latency = (time.perf_counter() - start) * 1000
    if hit is not None:
        return Verdict("regex", hit.action, f"{hit.id}: {hit.description}", latency_ms=latency)
    if flagged is None:
        return Verdict("regex", Action.ALLOW, latency_ms=latency)
    rule, action = flagged
    return Verdict("regex", action, f"{rule.id}: {rule.description}", latency_ms=latency)
