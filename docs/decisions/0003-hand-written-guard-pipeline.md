# 3. Hand-written guard pipeline

**Status:** Accepted

## Context

The guard pipeline is the core of the project: regex scan, injection classifier, main model with tools, output scan. Its logic needs to be visible and testable stage by stage.

## Decision

Implement the pipeline as plain Python. Each stage returns a uniform verdict (`allow`, `flag`, `block`, reason, score, latency).

## Alternatives

- **LLM Guard, NeMo Guardrails, LangChain.** Faster to stand up, but the security decisions would live in library internals and configuration, hard to inspect, ablate, or measure per layer.

## Consequences

More code to write and test. Every layer can be switched off independently, which the evaluation harness relies on for ablation results.
