import sys

import pytest
from scripts import setup

from supportbot.config import load_settings


class FakeOllama:
    def __init__(self, host):
        self.host = host
        self.pulled = []

    def pull(self, model, stream=False):
        self.pulled.append(model)
        return iter([{"status": "pulling manifest"}, {"status": "success"}])


def test_pull_models_uses_client_at_configured_host(monkeypatch):
    clients = []

    def make_client(host):
        clients.append(FakeOllama(host))
        return clients[-1]

    monkeypatch.setattr(setup.ollama, "Client", make_client)
    settings = load_settings({"OLLAMA_HOST": "http://ollama:11434"})
    setup.pull_models(settings)
    assert [c.host for c in clients] == ["http://ollama:11434"]
    assert clients[0].pulled == ["qwen3:8b", "llama-guard3:8b"]


def test_pull_shows_progress_in_ten_percent_steps(monkeypatch, capsys):
    class Progress(FakeOllama):
        def pull(self, model, stream=False):
            yield {"status": "pulling manifest"}
            for done in (0, 5, 12, 19, 55, 100):
                yield {"status": "pulling abc123", "total": 100, "completed": done}
            yield {"status": "success"}

    monkeypatch.setattr(setup.ollama, "Client", Progress)
    setup.pull_models(load_settings({}))
    lines = [line.strip() for line in capsys.readouterr().out.splitlines()]
    assert lines[1:9] == [
        "pulling manifest",
        "pulling abc123: 0%",
        "pulling abc123: 10%",
        "pulling abc123: 50%",
        "pulling abc123: 100%",
        "success",
        "[2/4] ollama pull llama-guard3:8b",
        "pulling manifest",
    ]


def test_hf_downloads_skip_unused_weight_formats(monkeypatch):
    calls = []
    monkeypatch.setattr(setup, "snapshot_download", lambda model, **kw: calls.append((model, kw)))
    setup.download_hf_models(load_settings({}))
    assert [model for model, _ in calls] == [
        "protectai/deberta-v3-base-prompt-injection-v2",
        "BAAI/bge-small-en-v1.5",
    ]
    for _, kwargs in calls:
        assert {"onnx/*", "*.onnx", "*.bin"} <= set(kwargs["ignore_patterns"])


@pytest.mark.parametrize(
    ("env", "argv", "expected"),
    [
        (None, [], "default"),
        ("low", [], "low"),
        ("low", ["--profile", "default"], "default"),
    ],
)
def test_profile_defaults_to_environment(monkeypatch, env, argv, expected):
    # main() writes the profile into os.environ; setenv first so monkeypatch restores it
    monkeypatch.setenv("SUPPORTBOT_PROFILE", env or "")
    if env is None:
        monkeypatch.delenv("SUPPORTBOT_PROFILE")
    monkeypatch.setattr(sys, "argv", ["setup.py", *argv])
    seen = []
    monkeypatch.setattr(setup, "check_ollama", lambda s: seen.append(s.profile))
    monkeypatch.setattr(setup, "pull_models", lambda s: None)
    monkeypatch.setattr(setup, "download_hf_models", lambda s: None)
    monkeypatch.setattr(setup.seed, "main", lambda: None)
    setup.main()
    assert seen == [expected]
