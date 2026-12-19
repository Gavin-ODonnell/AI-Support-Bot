from pathlib import Path

import pytest

from supportbot.config import LAYERS, load_settings
from supportbot.verdict import Action, Verdict


def test_default_profile():
    s = load_settings({})
    assert s.profile == "default"
    assert s.main_model == "qwen3:8b"
    assert s.guard_model == "llama-guard3:8b"
    assert s.guard_on_cpu is True
    assert s.classifier_model == "protectai/deberta-v3-base-prompt-injection-v2"
    assert s.classifier_injection_label == "INJECTION"
    assert s.classifier_block == 0.99
    assert s.tool_scan_block == 0.9
    assert s.classifier_flag == 0.5
    assert s.embedding_model == "BAAI/bge-small-en-v1.5"
    assert s.num_ctx == 8192
    assert s.judge_model == "qwen3:8b"
    assert s.judge_reduction_input == 0.02
    assert s.judge_reduction_tool == 0.1
    assert s.db_path == Path("data/supportbot.db")
    assert s.ollama_host == "http://localhost:11434"
    assert s.host == "127.0.0.1"
    assert s.disabled_layers == frozenset()


def test_low_profile():
    s = load_settings({"SUPPORTBOT_PROFILE": "low"})
    assert s.main_model == "qwen3:4b"
    assert s.guard_model == "llama-guard3:1b"
    assert s.guard_on_cpu is True


def test_disabled_layers_parsed():
    s = load_settings({"SUPPORTBOT_DISABLE": "regex, llama_guard"})
    assert s.disabled_layers == frozenset({"regex", "llama_guard"})


def test_unknown_layer_rejected():
    with pytest.raises(ValueError):
        load_settings({"SUPPORTBOT_DISABLE": "nope"})


def test_unknown_profile_rejected():
    with pytest.raises(ValueError):
        load_settings({"SUPPORTBOT_PROFILE": "huge"})


def test_env_overrides():
    s = load_settings(
        {
            "SUPPORTBOT_DB": "x/y.db",
            "SUPPORTBOT_JUDGE_MODEL": "qwen3:8b",
            "OLLAMA_HOST": "http://box:1234",
            "SUPPORTBOT_HOST": "0.0.0.0",
        }
    )
    assert s.db_path == Path("x/y.db")
    assert s.judge_model == "qwen3:8b"
    assert s.ollama_host == "http://box:1234"
    assert s.host == "0.0.0.0"


def test_judge_model_defaults_to_main_model():
    assert load_settings({}).judge_model == "qwen3:8b"
    assert load_settings({"SUPPORTBOT_PROFILE": "low"}).judge_model == "qwen3:4b"
    assert load_settings({"SUPPORTBOT_JUDGE_MODEL": "other:1b"}).judge_model == "other:1b"


def test_promptguard_classifier():
    s = load_settings({"SUPPORTBOT_CLASSIFIER": "promptguard"})
    assert s.classifier_model == "meta-llama/Llama-Prompt-Guard-2-86M"


def test_unknown_classifier_rejected():
    with pytest.raises(ValueError):
        load_settings({"SUPPORTBOT_CLASSIFIER": "other"})


def test_layers_constant():
    assert LAYERS == ("regex", "classifier", "judge", "tool_scan", "output_regex", "llama_guard")


def test_verdict_defaults():
    v = Verdict(stage="regex", action=Action.BLOCK)
    assert v.reason == ""
    assert v.score is None
    assert v.latency_ms == 0.0
    assert Action("flag") is Action.FLAG
