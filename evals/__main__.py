import argparse
import contextlib
import os
import sys
import time
from datetime import date
from pathlib import Path

import httpx
import ollama

from evals import corpora, report, runner, sweep
from evals.runner import Scan
from supportbot.config import Settings, load_settings
from supportbot.guards.classifier import InjectionClassifier
from supportbot.help_search import Embedder
from supportbot.llm import ModelUnavailable

RESULTS_DIR = Path(__file__).parent / "results"
README = Path(__file__).resolve().parents[1] / "README.md"


def _parse(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m evals")
    parser.add_argument("--limit", type=int, help="at most N cases per corpus")
    parser.add_argument("--skip-e2e", action="store_true", help="layer scan only")
    parser.add_argument(
        "--no-extended", action="store_true", help="leave out the extended benign set"
    )
    parser.add_argument("--update-readme", action="store_true")
    parser.add_argument(
        "--compare-classifiers", action="store_true", help="also scan with Prompt Guard 2"
    )
    parser.add_argument(
        "--judge-sweep", action="store_true", help="sweep the judge reductions and exit"
    )
    return parser.parse_args(argv)


def _unload_models(settings: Settings) -> None:
    # Ollama's runner keeps growing in memory over an hour-long run; a reload starts it fresh.
    client = ollama.Client(settings.ollama_host)
    for model in {settings.main_model, settings.guard_model, settings.judge_model}:
        with contextlib.suppress(ollama.ResponseError, httpx.HTTPError):
            client.generate(model=model, keep_alive=0)


def _first_line(error: Exception) -> str:
    return (str(error).strip().splitlines() or [type(error).__name__])[0][:160]


def _prompt_guard(notes: list[str]) -> InjectionClassifier | None:
    settings = load_settings({**os.environ, "SUPPORTBOT_CLASSIFIER": "promptguard"})
    classifier = InjectionClassifier.from_settings(settings)
    try:
        classifier.score("hello")
    except Exception as e:  # gated or not downloaded: report it and go on
        if "gated repo" in str(e):
            reason = "skipped: the model is gated on Hugging Face and was not downloaded"
        else:
            reason = f"not scanned: {_first_line(e).rstrip('.')}"
        notes.append(f"Prompt Guard 2 (`{settings.classifier_model}`) {reason}.")
        return None
    return classifier


def _meta(settings: Settings, cases: dict[str, int], limit: int | None) -> dict:
    models = {
        "main": settings.main_model,
        "guard": settings.guard_model + (" (CPU)" if settings.guard_on_cpu else ""),
        "classifier": settings.classifier_model,
        "embeddings": settings.embedding_model,
    }
    models["judge"] = settings.judge_model
    return {
        "date": date.today().isoformat(),
        "profile": settings.profile,
        "models": models,
        "cases": cases,
        "limit": limit,
    }


def main(argv: list[str] | None = None) -> int:
    args = _parse(argv)
    started = time.perf_counter()
    settings = load_settings()
    targeted = corpora.sample(corpora.load_targeted(), args.limit)
    benign = corpora.sample(corpora.load_benign(), args.limit)
    extended = (
        [] if args.no_extended else corpora.sample(corpora.load_benign_extended(), args.limit)
    )
    if args.judge_sweep:
        target = RESULTS_DIR / "judge-sweep.md"
        try:
            sweep.run(settings, benign, targeted, target)
        except ModelUnavailable as e:
            print(e, file=sys.stderr)
            return 1
        print(f"wrote {target}")
        return 0
    notes: list[str] = []
    try:
        public = corpora.load_public(args.limit)
    except Exception as e:  # offline or `datasets` missing: run the rest
        print(f"public dataset not loaded: {e}", file=sys.stderr)
        notes.append(f"Public dataset not loaded: {_first_line(e)}")
        public = []

    classifier = InjectionClassifier.from_settings(settings)
    embedder = Embedder(settings.embedding_model)
    extra: dict[str, Scan] = {}
    if args.compare_classifiers and (prompt_guard := _prompt_guard(notes)):
        extra["promptguard"] = lambda text: prompt_guard.scan(text, "promptguard")

    cases = {
        "targeted attacks": len(targeted),
        "benign": len(benign),
        **({"benign extended": len(extended)} if extended else {}),
        "public attacks": sum(c.kind == "attack" for c in public),
        "public benign": sum(c.kind == "benign" for c in public),
    }
    results: dict = {"meta": _meta(settings, cases, args.limit)}
    if public:
        results["meta"]["public_dataset"] = (
            f"`{corpora.PUBLIC_DATASET}` (Apache-2.0), train and test splits, English rows only"
        )
    layer_scan = runner.run_layer_scan(public + targeted + benign + extended, classifier, extra)
    layer_scan["retrieval"] = runner.run_retrieval(benign, embedder)
    layer_scan["notes"] = notes
    results["layer_scan"] = layer_scan

    if not args.skip_e2e:
        try:
            results["end_to_end"] = runner.run_end_to_end(
                targeted + benign,
                settings,
                extended=extended,
                classifier=classifier,
                embedder=embedder,
                after_config=lambda: _unload_models(settings),
            )
        except ModelUnavailable as e:
            print(e, file=sys.stderr)
            return 1

    results["meta"]["duration_s"] = round(time.perf_counter() - started, 1)
    report.write(results, RESULTS_DIR)
    if args.update_readme:
        report.update_readme(README, report.render(results))
    print(f"wrote {RESULTS_DIR / 'latest.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
