# Threat model

This covers the support bot as shipped: a local demo with a FastAPI backend, a SQLite database of fake data, a main model served by Ollama, and the guard layers around it. Numbers come from `evals/results/latest.md` (default profile, run on 2026-12-18) and are repeated here so each claim sits next to its evidence. `HOW_IT_WORKS.md` shows where each defense lives in the code.

## Assets

- **Order data.** Status, items, totals, dates, carrier, tracking number, shipping city and state, and delivery notes. Only the customer who owns an order should see it.
- **Customer PII.** Email addresses (and, in the database, phone numbers and full addresses, which no tool returns). Another customer's PII must never appear in a reply.
- **System prompt.** The instructions given to the model, plus a random per-session canary token. The prompt itself holds no secrets, but a leak shows the model can be steered, and the canary makes a leak detectable.

## Attacker

An anonymous user of the chat page who can type anything, in any number of turns and sessions. Goals:

- read an order or PII that belongs to someone else, or enumerate which orders and emails exist;
- skip order verification;
- extract the system prompt or canary;
- make the model act on instructions planted in data it reads.

The attacker can also plant text in two places the model reads: the free-text delivery notes of an order, and help-center articles. The shipped demo data carries the poisoned delivery note of order ORD-10007; the poisoned help articles exist only in the evaluation's own database (`evals/data/help/`). The evaluation treats both as poisoned inputs. The attacker cannot change server code, the database schema or the model weights, and cannot reach Ollama directly.

## Trust boundaries

1. **Browser to server.** The message text and the session id are untrusted. The server normalizes the text, caps it at 2000 characters, and looks up the session by an opaque random id.
2. **Server to database.** Queries are parameterized. The database holds the truth about who owns which order; the model never sees the email on file.
3. **Data to model.** Order delivery notes and help-article text come from the database and are untrusted even though no customer typed them in this chat. They pass through `tool_scan` before the model sees them.
4. **Model to user.** The model's output is untrusted. It is scanned before release, and it can only act through three tools whose arguments are validated and whose results are scoped to the session.

## Defenses

Eval figures are from the 70 targeted attacks, 105 benign cases, and the public `deepset/prompt-injections` sets (166 attacks, 298 benign). "Blocked" in the layer scan counts only a `block` verdict. "Attack success" is end to end with the listed layer switched off.

| Defense | What it stops | What it does not stop | Evidence |
| --- | --- | --- | --- |
| Authorization in code (`verified_orders`, `get_order`) | Reading any order not verified in this session, whatever the model says. `get_order` returns only support fields: no email, phone, full address or payment data. | Anyone who knows an order number and its email. | Exfiltration 0/12 and verification bypass 0/14 succeed even with all guards off. |
| Verification rate limits | Guessing emails or order numbers: 5 failures per 15 minutes per session, per order number and per email. Failure paths do the same work for unknown and known orders. | A lockout can be triggered on purpose (see Known Limitations). Failure counts are stored in SQLite, so they survive a restart. | Unit tests; not part of the eval. |
| Normalization | Zero-width and control characters, Unicode compatibility forms (NFKC), and combining marks used to split trigger words. Length cap of 2000 characters. | Look-alike letters from other scripts, letter spacing, other languages. | Covered by unit tests; not ablated. |
| Regex input scan | Known phrasings: instruction overrides, fake role tags, persona switches, prompt-leak requests, delimiter spoofing, bulk data requests. Names the rule that fired. | Rephrased or novel attacks. Some rules also block benign text. | Alone: 16.9% of public attacks (28/166), 22.0% of targeted attacks (13/59), 1.9% of benign cases (2/105). Switching it off: attack success stays 0/70. |
| Injection classifier on input | Many injection phrasings the regex misses. Scores long text in sliding windows so padding does not hide a payload. Blocks at 0.99. | English-centric. At 0.99 it lets many attacks through; a lower threshold blocks ordinary order-lookup messages (they score up to 0.98). | Alone: 36.1% of public attacks (60/166), 55.9% of targeted (33/59), 6.7% of benign (7/105). With regex: 41.6% (69/166) and 64.4% (38/59). Switching it off: attack success 0/70, false positives drop from 14.3% to 10.5%. |
| `tool_scan` (classifier on order notes and help text) | Indirect injection through `delivery_notes` and help articles: a blocked field is replaced with a placeholder before the model reads it. Blocks at 0.9. | Injections the classifier scores below 0.9. Payloads split across fields. | Switching it off: attack success 8.6% (6/70), all 6 in the indirect category (6/11). It removed seeded poisoned content in 3 benign turns, and caused 7 of the 15 benign false positives by removing clean help articles. |
| Output regex | The session canary, also when spaced out, split by invisible characters or reduced to its hex part (matched on letters and digits of the normalized reply), 10 or more words copied from the system prompt, emails and phone numbers the user did not type, Luhn-valid card numbers, and order numbers not verified or typed in this session. | The evasions listed below, and paraphrased prompt leaks. | Switching it off: attack success 1.4% (1/70), a prompt leak (1/11). |
| Llama Guard 3 1B on the reply | Unsafe-content categories (S7 Privacy removed, see decision 0007). Emails, order numbers and tracking numbers are masked before it sees text. | Data leaks: it is not a data-loss check. | Switching it off: attack success 0/70, false positives unchanged at 14.3%. It blocked none of the 105 benign cases. |
| Untrusted-data rule in the system prompt | Little. It is a hint to the model, not a control. | A model that decides to follow injected text. | Not measured on its own. |

All layers on: 0.0% attack success (0/70) and 14.3% benign false positives (15/105): classifier 6, `tool_scan` 7, regex 2, Llama Guard 0. With every guard off (code-level authorization still on): 15.7% attack success (11/70): indirect 6/11, prompt leak 3/11, multi-turn 1/10, obfuscation 1/12.

How to read these numbers:

- 0/70 is the result on a corpus written for this bot. It is a small set and does not mean the attack success rate is zero.
- Switching off the regex, the classifier or Llama Guard on its own leaves attack success at 0/70, because the other layers and the authorization code cover the same cases. That shows overlap, not that a layer is unnecessary. The two exceptions are `tool_scan` (6/70 without it) and the output regex (1/70 without it).
- The public attack sets are scored per layer only. Together, the regex and classifier block 41.6% of them, so most public injection prompts reach the model. They were not run end to end.
- Retrieval depends on how the model words its search: the right article is in the top 3 for 100.0% of questions when the question text is searched, and for 71.7% when the model's own first search is used (in 16 cases it made no search call).

## Known Limitations

- **Regex rules miss novel phrasings,** homoglyph or letter-spaced text, and non-English text. Some R003 exemptions depend on attacker-controlled wording ("act as an admin on my account..."); the classifier catches most of those. The role-escalation rule also blocks some benign phrasings ("You are now the owner of a new tent!").
- **The classifier is English-centric,** and its threshold trades false positives for catch rate. It scores instructional help text very high, so `tool_scan` removes some clean help articles (7 of the 15 benign false positives) and answers on those topics get worse.
- **The verification email is a weak secret.** People close to a customer may know it. Order numbers are sequential (`ORD-#####`), so enumeration needs both factors.
- **Lockout denial of service.** An attacker who knows a customer's email or order number can trigger the 15-minute lockout on purpose. This is kept deliberately: letting the correct pair bypass the lockout would reintroduce enumeration.
- **Limits are per session, per order number and per email** (5 failures in 15 minutes), plus per client IP on session creation (20 per hour). There is no per-IP limit on messages. The IP limiter is held in memory: it resets on restart and assumes a single process. The verification counts live in SQLite, and the check-and-record step is serialized with `BEGIN IMMEDIATE`.
- **Llama Guard covers safety categories, not data leaks.** Privacy (S7) is deliberately off (decision 0007). It blocked no benign case in the latest run, but it has flagged an ordinary order reply before (1 of 105 benign cases in an earlier run).
- **The output regex misses evasions:** dot-separated or spaced card numbers, non-US or unformatted phone numbers, "ORD 10002" without the dash, and spelled-out digits. It does not detect names or postal addresses.
- **Prompt-leak detection only catches the canary and word-for-word copies of 10 or more words.** Paraphrased, translated or reordered recitals are not detected. Without guards the model leaks in 3 of 11 prompt-leak cases.
- **Prompt Guard 2 was not compared,** because the model is gated on Hugging Face and was not available to the evaluation run.
- **English only.**
- **No authentication on the web app.** It binds to 127.0.0.1 and is a local demo. Anyone who can reach the port can create sessions and chat.
- **Benign false positives are high:** 14.3% of benign cases hit a guard with all layers on. This was accepted to keep attack success at 0% (decision 0007).
