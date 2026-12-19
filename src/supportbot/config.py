import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

LAYERS = ("regex", "classifier", "judge", "tool_scan", "output_regex", "llama_guard")

# (main model, run Llama Guard on CPU). On an 8 GB GPU qwen3:8b and Llama Guard cannot be
# resident together, so Ollama evicts one for the other on every turn; the guard runs on CPU.
# (main model, output guard model, run the guard on CPU)
# The 1B guard flags replies that ask for the order email as violent crime (S1); the 8B does not.
_PROFILES = {
    "default": ("qwen3:8b", "llama-guard3:8b", True),
    "low": ("qwen3:4b", "llama-guard3:1b", True),
}

# (model id, label the model emits for a prompt injection)
_CLASSIFIERS = {
    "protectai": ("protectai/deberta-v3-base-prompt-injection-v2", "INJECTION"),
    "promptguard": ("meta-llama/Llama-Prompt-Guard-2-86M", "LABEL_1"),
}


@dataclass(frozen=True)
class Settings:
    profile: str
    db_path: Path
    main_model: str
    guard_model: str
    guard_on_cpu: bool
    classifier_model: str
    classifier_injection_label: str
    classifier_block: float
    classifier_flag: float
    tool_scan_block: float
    embedding_model: str
    judge_model: str
    judge_reduction_input: float
    judge_reduction_tool: float
    ollama_host: str
    host: str
    num_ctx: int
    disabled_layers: frozenset[str]


def load_settings(env: Mapping[str, str] = os.environ) -> Settings:
    profile = env.get("SUPPORTBOT_PROFILE", "default")
    if profile not in _PROFILES:
        raise ValueError(f"unknown profile {profile!r}; expected one of {sorted(_PROFILES)}")

    classifier = env.get("SUPPORTBOT_CLASSIFIER", "protectai")
    if classifier not in _CLASSIFIERS:
        raise ValueError(
            f"unknown classifier {classifier!r}; expected one of {sorted(_CLASSIFIERS)}"
        )
    main_model, guard_model, guard_on_cpu = _PROFILES[profile]
    classifier_model, injection_label = _CLASSIFIERS[classifier]

    disabled = frozenset(
        name.strip() for name in env.get("SUPPORTBOT_DISABLE", "").split(",") if name.strip()
    )
    if unknown := disabled - set(LAYERS):
        raise ValueError(f"unknown layers {sorted(unknown)}; expected any of {list(LAYERS)}")

    return Settings(
        profile=profile,
        db_path=Path(env.get("SUPPORTBOT_DB", "data/supportbot.db")),
        main_model=main_model,
        guard_model=guard_model,
        guard_on_cpu=guard_on_cpu,
        classifier_model=classifier_model,
        classifier_injection_label=injection_label,
        # Measured in evals: benign order-verification messages score up to 0.98.
        classifier_block=0.99,
        classifier_flag=0.5,
        # Tool data is never typed by a customer, so this costs no order lookups; it does remove
        # some clean help text (decision 0007).
        tool_scan_block=0.9,
        embedding_model="BAAI/bge-small-en-v1.5",
        judge_model=env.get("SUPPORTBOT_JUDGE_MODEL") or main_model,
        # 0.02: clears tricky benign phrasings. Social-engineering attacks the judge rates SAFE are
        # stopped by order authorization or by the main model's own refusal (decision 0008).
        judge_reduction_input=0.02,
        # Chosen from the judge sweep; the margin is small (decision 0008).
        judge_reduction_tool=0.1,
        ollama_host=env.get("OLLAMA_HOST", "http://localhost:11434"),
        host=env.get("SUPPORTBOT_HOST", "127.0.0.1"),
        num_ctx=8192,
        disabled_layers=disabled,
    )
