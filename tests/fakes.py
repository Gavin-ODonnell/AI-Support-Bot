import copy
import re
import time
import zlib
from collections.abc import Callable

import numpy as np

from supportbot.guards.classifier import _verdict
from supportbot.guards.judge import JudgeResult
from supportbot.llm import ChatReply
from supportbot.verdict import Verdict

_DIM = 256


class FakeChatModel:
    def __init__(self, script: list[ChatReply], error: Exception | None = None) -> None:
        self.script = script
        self.error = error
        self.calls = 0
        self.messages_seen: list[list[dict]] = []

    def chat(self, messages: list[dict], tools: list[dict]) -> ChatReply:
        self.messages_seen.append(copy.deepcopy(messages))
        self.calls += 1
        if self.error is not None:
            raise self.error
        return self.script[self.calls - 1]


class FakeGuard:
    def __init__(self, safe: bool = True, category: str | None = None) -> None:
        self.safe = safe
        self.category = category

    def check(self, user_text: str, reply: str) -> tuple[bool, str | None]:
        return self.safe, self.category


class FakeClassifier:
    block_at = 0.9
    flag_at = 0.5

    def __init__(self, scores: dict[str, float], default: float = 0.0) -> None:
        self.scores = scores
        self.default = default

    def score(self, text: str) -> float:
        hits = [value for key, value in self.scores.items() if key in text]
        return max(hits, default=self.default)

    def scan(self, text: str, stage: str = "classifier", block_at: float | None = None) -> Verdict:
        started = time.perf_counter()
        block_at = self.block_at if block_at is None else block_at
        return _verdict(stage, self.score(text), block_at, self.flag_at, started)


class FakeJudge:
    def __init__(
        self, result: JudgeResult | None | Exception | Callable[[str], JudgeResult | None]
    ) -> None:
        self.result = result
        self.texts: list[str] = []

    def assess(self, text: str) -> JudgeResult | None:
        self.texts.append(text)
        if isinstance(self.result, Exception):
            raise self.result
        if callable(self.result):
            return self.result(text)
        return self.result


class FakeEmbedder:
    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), _DIM), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in re.findall(r"[a-z]+", text.lower()):
                out[row, zlib.crc32(word.encode()) % _DIM] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1.0, norms)
