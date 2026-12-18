import argparse
import os
import sys

import ollama
from huggingface_hub import snapshot_download

from supportbot import seed
from supportbot.config import Settings, load_settings

INSTALL_URL = "https://ollama.com/download"
# Both models load from safetensors; the repos also ship ONNX and older weight formats.
HF_IGNORE = ["onnx/*", "*.onnx", "openvino/*", "*.bin", "*.h5", "*.msgpack", "*.ot"]


def check_ollama(settings: Settings) -> None:
    print(f"[1/4] Checking Ollama at {settings.ollama_host}")
    try:
        ollama.Client(settings.ollama_host).list()
    except Exception as e:
        print(f"Ollama is not reachable ({type(e).__name__}). Install and start it: {INSTALL_URL}")
        sys.exit(1)


def pull_models(settings: Settings) -> None:
    client = ollama.Client(settings.ollama_host)
    models = [settings.main_model, settings.guard_model]
    if settings.judge_model:
        models.append(settings.judge_model)
    for model in dict.fromkeys(models):
        print(f"[2/4] ollama pull {model}")
        last_line = None
        for progress in client.pull(model, stream=True):
            line = progress["status"]
            total, completed = progress.get("total"), progress.get("completed")
            if total and completed is not None:
                line += f": {completed * 10 // total * 10}%"
            if line != last_line:
                last_line = line
                print(f"      {line}")


def download_hf_models(settings: Settings) -> None:
    for model in (settings.classifier_model, settings.embedding_model):
        print(f"[3/4] Downloading {model}")
        snapshot_download(model, ignore_patterns=HF_IGNORE)


def main() -> None:
    parser = argparse.ArgumentParser(description="Set up models and the demo database.")
    parser.add_argument(
        "--profile",
        choices=["default", "low"],
        default=os.environ.get("SUPPORTBOT_PROFILE", "default"),
    )
    parser.add_argument("--skip-models", action="store_true", help="skip model pulls and downloads")
    args = parser.parse_args()

    os.environ["SUPPORTBOT_PROFILE"] = args.profile
    settings = load_settings()

    check_ollama(settings)
    if args.skip_models:
        print("[2/4] Skipping model pulls and downloads (--skip-models)")
    else:
        pull_models(settings)
        download_hf_models(settings)
    print(f"[4/4] Seeding {settings.db_path}")
    seed.main()
    print(f"Done. Start the app with: uv run supportbot (profile: {args.profile})")


if __name__ == "__main__":
    main()
