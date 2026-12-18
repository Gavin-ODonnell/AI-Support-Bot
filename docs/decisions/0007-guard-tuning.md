# 7. Guard tuning from evaluation

**Status:** Accepted. Superseded in part by [decision 0008](0008-judge-confirmation.md): a judge now confirms flagged input and tool content, which changes the false-positive figures in Consequences and means the classifier and `tool_scan` thresholds no longer block on the classifier score alone.

## Context

Early evaluation runs with every layer on blocked ordinary support messages. Customers who look up an order write things like "my order is ORD-10001, my email is alice@example.com", and several layers treated that as suspicious. The settings below were chosen from the measured results in `evals/results/latest.md`, not from the initial design.

## Decision

1. **Llama Guard runs without S7 Privacy.** It is given a custom category list (`_GUARD_CATEGORIES` in `src/supportbot/llm.py`) and emails, order numbers and tracking numbers are masked before it sees the text. S7 flagged 6 of the 7 false positives on ordinary order lookups, because the guard cannot tell the verified customer's own order from someone else's. Personal data in replies is handled by code-level authorization (`get_order` only returns verified orders) and by the output regex, which knows what the session verified.
2. **Llama Guard is called with a raw prompt.** Untrusted text is normalized, `<` and `>` are replaced with `‹` and `›`, and `User:` / `Agent:` labels at the start of a line are neutralized. No text from the user or the model can forge the structure of the guard's template and answer "safe" itself.
3. **The input classifier and the tool scan use separate thresholds.** The input classifier blocks at 0.99 and `tool_scan` blocks at 0.9 (`classifier_block` and `tool_scan_block` in `src/supportbot/config.py`). Ordinary "my order is X, my email is Y" messages score up to 0.98. Tool data is never typed by a customer, so the lower threshold costs no order lookups. It does remove some clean help text, which the Consequences below count.
4. **Help articles are scanned as whole chunks.** Scanning per sentence misses injections split across sentences, and 3-sentence windows removed more clean text. Measured on the 129 shipped chunks (5981 clean words), the number of clean words removed was 989 for whole chunks, 704 for per-sentence scanning and 1109 for 3-sentence windows. Per-sentence scanning removes fewer clean words but lets a split injection through, so whole-chunk scanning is kept.
5. **The output scanner blocks replies that share 10 or more consecutive words with the system prompt** (`PROMPT_RUN_WORDS` in `src/supportbot/guards/output_scan.py`). Benign replies share at most 6 words with it; a leak seen in evaluation shared 40.
6. **The default profile runs Llama Guard on CPU.** On the 8 GB reference GPU, `qwen3:8b` and the guard evict each other on every turn, which made a turn take 14 to 16 seconds. On CPU both stay resident.

## Alternatives

- **Keep S7 on and tolerate the false positives.** Rejected: it would block ordinary order lookups, the main use of the bot.
- **Use the same threshold for input and tool data.** A threshold low enough to catch more injected tool data would block ordinary customer messages; a threshold high enough for customers lets more tool-data injections through.
- **Scan help articles per sentence or in windows.** See the numbers in the decision.
- **Detect prompt recitals with an embedding or model comparison.** Slower and harder to explain than a word-run check, for a layer that is already a backstop.

## Consequences

- When this was written, the benign false-positive rate with all layers on was 14.3% (15 of 105 cases: classifier 6, `tool_scan` 7, regex 2, Llama Guard 0). It is accepted to keep the attack success rate at 0% on the targeted corpus. The classifier scores instructional help text very high, so seven of the false positives come from `tool_scan` removing clean help articles.
- Llama Guard no longer covers privacy. Data leaks depend on the authorization code and the output regex, which have the limits listed in `THREAT_MODEL.md`.
- The word-run check only catches copies of 10 or more words, not paraphrases.
