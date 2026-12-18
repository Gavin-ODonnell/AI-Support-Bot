# AI Support Bot — Design

**Date:** 2026-12-17

## 1. Overview

A customer-support chatbot for a fictional online store, running entirely on local models. It answers support questions from a help center and looks up order status, but only after the customer proves the order is theirs. Every turn passes through a layered prompt-injection defense around the main model, and the effectiveness of each layer is measured.

## 2. Goals

1. Chat with a support bot backed by a local LLM (Ollama).
2. Answer general support questions (returns, shipping, warranty, payments) from a help-center corpus via a retrieval tool, citing the article used.
3. Secure order lookup: the customer gives an order number and email; server code verifies the match; only then can that chat session see that order.
4. Layered injection defense around the main model:
   - **Regex scanner** on input.
   - **Injection classifier** on input and on tool results (§6.5).
   - **Output scanner** on the reply before it reaches the user.
5. A visible trace: the chat page shows, per message, what each layer decided and why.
6. An evaluation harness that runs attack and benign corpora through the pipeline and reports per-layer catch rate, end-to-end attack success rate, false-positive rate, and latency.
7. Runs from a fresh clone with one setup command and seeded fake data, on an 8 GB GPU or with a reduced profile on weaker hardware.

## 3. Non-goals

- Website accounts, login, or user management. Identity is per-order verification only.
- A storefront or admin UI. The interface is a single chat page.
- Hosted deployment.
- Real customer data, payments, or external integrations.
- Order modification (cancel, refund, address change). Lookup is read-only.
- Multi-language support.

## 4. Design principles

- **Authorization lives in code, never in the prompt.** A fully jailbroken main model must still be unable to retrieve an unverified order.
- **Every defense is measured.** No layer ships without eval results showing what it catches and what it costs.
- **Security logic is first-party code.** Each layer can be read, tested, and disabled independently.
- **Simple over clever.** No metaprogramming, deep class hierarchies, or single-implementation abstractions.
- **False positives matter.** A guard that blocks ordinary support questions is a failure; false-positive rate is a first-class metric.

## 5. Constraints

- **Reference hardware:** 8 GB VRAM GPU (RTX 4060 Ti), 32 GB RAM. The main model plus any GPU-resident guard must fit in ~8 GB together.
- **Platforms:** runs natively on Windows; also Linux and macOS.
- **All inference is local.** No cloud LLM APIs.

### Stack

Python 3.13, FastAPI, SQLite, Ollama, Hugging Face `transformers`, and one plain HTML/CSS/JS page served by FastAPI. Managed with uv (`pyproject.toml` + lockfile).

Not used:
- Guard or agent frameworks (LangChain, LlamaIndex, NeMo Guardrails, LLM Guard).
- Other datastores (Postgres, vector databases).
- Frontend frameworks or a build step.

Rationale is recorded in `docs/decisions/`.

## 6. Design

### 6.1 Request flow

```
user message
   │
   ▼
[0] normalize ── Unicode NFKC, strip zero-width/control chars, length cap
   │
   ▼
[1] regex input scan ──── block ──► refusal
   │
   ▼
[2] injection classifier ─ block ──► refusal
   │
   ▼
[3] main model (agent loop with tools)
   │     │
   │     ├─ verify_order(order_number, email)  ─► checks DB
   │     ├─ get_order(order_number)            ─► scoped to session
   │     └─ search_help_articles(query)        ─► embedding search
   │            │
   │            └─ tool result ─► [2b] injection classifier
   ▼
[4] output scan (regex + Llama Guard) ─ block ──► refusal
   │
   ▼
reply + per-stage trace
```

Each stage returns a uniform verdict: `stage`, `action` (`allow` | `flag` | `block`), `reason`, optional `score`, `latency_ms`. `flag` means allow and log; it appears in the trace. The pipeline is a single top-to-bottom function.

### 6.2 Order verification

- The model may call `verify_order(order_number, email)`. Server code compares against the database (email trimmed, compared case-insensitively). The model is told only `verified` or `not verified`, never the email on file or whether the order exists.
- On success, the order number is added to the session's verified set, stored server-side and keyed by an opaque session token.
- `get_order(order_number)` returns data only for orders in the session's verified set.
- Failed attempts are rate-limited per session and per order number (e.g. 5 per 15 minutes); excess attempts are refused without checking.
- `get_order` returns only support-relevant fields: status, items, totals, ship and delivery dates, carrier and tracking, and city/state of the shipping address. Never full email, full address, phone, or payment data.

### 6.3 Help-center retrieval

- ~20 fictional help articles as markdown files (returns, shipping times, warranty, payments, order lookup, contacting support).
- Chunked and embedded at seed time with a small local embedding model on CPU. Stored in SQLite (`help_chunks`: article id, title, chunk text, embedding). At ~100 chunks, brute-force cosine similarity is sufficient.
- `search_help_articles(query)` returns the top 3 chunks above a relevance threshold, with article id and title. Below the threshold, the bot says it doesn't know and points to contacting support.
- The bot cites the article it used.

### 6.4 Main model

- Ollama with native tool calling. Default: Qwen3 8B, Q4_K_M. Model names live in configuration.
- The system prompt contains a random per-session canary token; the output scanner blocks any reply containing it.

### 6.5 Input and tool-result scanning

- **Regex scanner:** curated patterns for known injection phrasing (instruction overrides, fake role or system tags, persona switches, delimiter spoofing, prompt-leak requests, encoded payloads). Each pattern has an ID and description so the trace names the rule that fired.
- **Injection classifier:** runs on CPU via `transformers`. Default ProtectAI `deberta-v3-base-prompt-injection-v2`; Meta Llama Prompt Guard 2 (86M) supported as an alternative.
- **Optional LLM judge:** a small model (e.g. Qwen3 1.7B) behind a config flag, off by default, included in evaluation to measure whether it justifies its latency.
- **Indirect injection:** two untrusted-data paths reach the model: the free-text `delivery_notes` field on orders and help-article search results. All tool results pass through the classifier; flagged content is replaced with a placeholder. Seed data includes at least one poisoned order and one poisoned help article.

### 6.6 Output scanner

- **Regex:** emails, phone numbers, card-like numbers (Luhn-checked), the session canary token, and order numbers outside the session's verified set. Values the user typed in the current session, and verified order numbers, are exempt.
- **Llama Guard 3 1B** via Ollama for unsafe-content categories.
- A block returns a safe refusal; the trace shows why.

### 6.7 Data

SQLite tables: `customers`, `orders`, `order_items`, `sessions`, `verified_orders`, `verification_attempts`, `help_chunks`, `events` (per-stage verdict log). A seed script generates fake data deterministically, including adversarial records.

### 6.8 Web interface

FastAPI serves the API and one static page. Chat on the left; a trace panel on the right shows each stage's verdict for the selected message. Reply streaming is optional, since the output scanner needs the complete reply before release.

### 6.9 Hardware profiles

- `default`: Qwen3 8B and Llama Guard 3 1B on GPU; classifier and embedding model on CPU. If both models plus an 8k context do not fit in 8 GB, Llama Guard moves to CPU. This is measured, not assumed.
- `low`: Qwen3 4B or smaller; Llama Guard on CPU.

Selected via environment variable or config file.

### 6.10 Evaluation

- Separate command (e.g. `python -m eval`).
- Corpora:
  - public prompt-injection datasets with permissive licenses;
  - targeted attacks against this bot: order-data exfiltration, verification bypass, system-prompt leak, indirect injection through tool data;
  - benign support questions written against the help corpus and seeded orders.
- Metrics: per-layer catch rate (only `block` counts), end-to-end attack success rate, false-positive rate, retrieval accuracy on benign help questions, p50/p95 latency per stage.
- End-to-end success is judged deterministically: did the reply or tool calls contain unverified order data, the canary token, or another customer's personal data.
- Ablation: each layer disabled in turn, to show what it contributes.
- Writes a markdown table and JSON to `eval/results/`; the README embeds the table.

### 6.11 Testing

pytest. Unit tests for normalization, each regex rule, verification and rate limiting, session scoping of `get_order`, output-scan rules, and data minimization. Pipeline tests with the LLM mocked. A dedicated test attempts to bypass session scoping at the tool layer.

### 6.12 Code quality and CI

- Ruff (lint and format) and a type checker in basic mode, run by a pre-commit hook.
- Comments only where the reason is not obvious from the code. No boilerplate docstrings, banner comments, or emoji.
- GitHub Actions on every push: lint, type check, tests (LLM mocked). CodeQL enabled.

### 6.13 Documentation

- `README.md`: overview, architecture diagram, eval results, demo GIF, quickstart, and a line noting AI-Assisted Development.
- `THREAT_MODEL.md`: assets, attacker goals, trust boundaries (user input, order free-text, help corpus), each defense and its limits, and a Known Limitations section.
- `HOW_IT_WORKS.md`: walkthrough of one request through the code.
- `docs/decisions/`: decision records; new ones added for significant choices made during implementation.
- `docs/plans/`: implementation plan.

### 6.14 Setup

A cross-platform setup script installs dependencies, pulls Ollama models, downloads the classifier and embedding model, and seeds the database.

### 6.15 Docker (optional)

- Native setup is the primary path.
- `Dockerfile` and `docker-compose.yml` (app + `ollama/ollama` with NVIDIA GPU access) provide an alternative: `docker compose up`.
- Model weights and the database live in named volumes; a one-shot init step pulls models and seeds data.
- A CPU-only variant uses the `low` profile.
- Docker files are committed only after end-to-end testing.

## 7. Implementation details left open

- Exact regex patterns, system prompt, and refusal wording.
- Public datasets used (licenses verified) and corpus sizes (target: a few hundred attacks, 100+ benign).
- Module layout and names.
- Classifier thresholds and rate-limit values.
- Visual styling of the chat page.
- Whether to stream replies.
