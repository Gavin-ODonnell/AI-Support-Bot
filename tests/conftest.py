import os

import pytest


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in list(os.environ):
        if name.startswith("SUPPORTBOT_") or name == "OLLAMA_HOST":
            monkeypatch.delenv(name)
