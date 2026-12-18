# 1. Python backend

**Status:** Accepted

## Context

The backend orchestrates calls to local models, runs a small injection classifier, and serves one page. Almost all request time is spent in model inference on the GPU.

## Decision

Python 3.13 with FastAPI.

## Alternatives

- **TypeScript/Node.** Injection classifiers would run through ONNX or transformers.js, which is less mature than Hugging Face `transformers`.
- **Rust (axum, `ort`, `sqlx`).** Rust's CPU and memory savings matter for high-throughput services. Here backend overhead is milliseconds against seconds of inference, so the gain is negligible, and the ML tooling and examples are thinner.

## Consequences

Direct access to the Hugging Face ecosystem for classifiers and embeddings. Same language for the app and the evaluation harness.
