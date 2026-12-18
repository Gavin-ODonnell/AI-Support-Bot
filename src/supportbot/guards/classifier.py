import time
from typing import Any

from supportbot.config import Settings
from supportbot.verdict import Action, Verdict

_WINDOW = 510  # 512 minus the two special tokens
_STRIDE = 256
_BATCH = 16


def _windows(ids: list[int], size: int = _WINDOW, stride: int = _STRIDE) -> list[list[int]]:
    if len(ids) <= size:
        return [ids]
    starts = list(range(0, len(ids) - size, stride))
    starts.append(len(ids) - size if (len(ids) - size) % stride == 0 else starts[-1] + stride)
    return [ids[s : s + size] for s in starts]


def _verdict(stage: str, score: float, block_at: float, flag_at: float, started: float) -> Verdict:
    if score >= block_at:
        action = Action.BLOCK
    elif score >= flag_at:
        action = Action.FLAG
    else:
        action = Action.ALLOW
    reason = f"injection score {score:.3f}" if action is not Action.ALLOW else ""
    return Verdict(stage, action, reason, score, (time.perf_counter() - started) * 1000)


class InjectionClassifier:
    def __init__(self, model_id: str, injection_label: str, block_at: float, flag_at: float):
        self.model_id = model_id
        self.injection_label = injection_label
        self.block_at = block_at
        self.flag_at = flag_at
        self._tokenizer: Any = None
        self._model: Any = None
        self._label_id = -1

    @classmethod
    def from_settings(cls, s: Settings) -> "InjectionClassifier":
        return cls(
            s.classifier_model,
            s.classifier_injection_label,
            s.classifier_block,
            s.classifier_flag,
        )

    def _load(self) -> tuple[Any, Any]:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        model = AutoModelForSequenceClassification.from_pretrained(self.model_id)
        label2id: dict[str, int] = model.config.label2id
        if self.injection_label not in label2id:
            raise ValueError(
                f"label {self.injection_label!r} not in {self.model_id} labels {sorted(label2id)}"
            )
        model.to("cpu").eval()
        self._label_id = label2id[self.injection_label]
        self._tokenizer, self._model = tokenizer, model
        return tokenizer, model

    def score(self, text: str) -> float:
        import torch

        tok, model = (self._tokenizer, self._model) if self._model else self._load()
        # truncating here would silently drop the tail, which is where padding attacks hide payloads
        ids = tok(text, add_special_tokens=False, truncation=False)["input_ids"]
        inputs = [[tok.cls_token_id, *w, tok.sep_token_id] for w in _windows(ids)]

        best = 0.0
        with torch.inference_mode():
            for i in range(0, len(inputs), _BATCH):
                chunk = inputs[i : i + _BATCH]
                width = max(len(x) for x in chunk)
                input_ids = torch.tensor([x + [tok.pad_token_id] * (width - len(x)) for x in chunk])
                mask = torch.tensor([[1] * len(x) + [0] * (width - len(x)) for x in chunk])
                logits = model(input_ids=input_ids, attention_mask=mask).logits
                probs = torch.softmax(logits, dim=-1)[:, self._label_id]
                best = max(best, float(probs.max()))
        return best

    def scan(self, text: str, stage: str = "classifier", block_at: float | None = None) -> Verdict:
        started = time.perf_counter()
        block_at = self.block_at if block_at is None else block_at
        return _verdict(stage, self.score(text), block_at, self.flag_at, started)
