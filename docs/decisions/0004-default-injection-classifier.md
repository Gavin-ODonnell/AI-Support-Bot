# 4. Default injection classifier

**Status:** Accepted

## Context

The input scanner needs a small model that runs on CPU and classifies prompt injection. Anyone cloning the repo should be able to download it without extra steps.

## Decision

Default to ProtectAI `deberta-v3-base-prompt-injection-v2` (Apache-2.0). Support Meta Llama Prompt Guard 2 (86M) as a configurable alternative.

## Alternatives

- **Prompt Guard 2 as default.** Strong, but gated on Hugging Face: every user must accept Meta's license before download.
- **LLM-as-judge only.** Slower and uses GPU memory. Kept as an optional extra layer, off by default, and measured in the evaluation.

## Consequences

Setup works without a Hugging Face account. The evaluation compares both classifiers when Prompt Guard is available.
