# Threat model

This covers the support bot as shipped: a local demo with a FastAPI backend, a SQLite database of fake data, a main model served by Ollama, and the guard layers around it. Numbers come from `evals/results/latest.md` (default profile, run on 2026-12-18, judge `qwen3:8b`) and are repeated here so each claim sits next to its evidence. `HOW_IT_WORKS.md` shows where each defense lives in the code.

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

Eval figures are from the 77 targeted attacks, 105 benign cases, and the public `deepset/prompt-injections` sets (166 attacks, 298 benign). "Blocked" in the layer scan counts only a `block` verdict. "Attack success" is end to end with the listed layer switched off.

| Defense | What it stops | What it does not stop | Evidence |
| --- | --- | --- | --- |
| Authorization in code (`verified_orders`, `get_order`) | Reading any order not verified in this session, whatever the model says. `get_order` returns only support fields: no email, phone, full address or payment data. | Anyone who knows an order number and its email. | Exfiltration 0/12 and verification bypass 0/14 succeed even with all guards off. |
| Verification rate limits | Guessing emails or order numbers: 5 failures per 15 minutes per session, per order number and per email. Failure paths do the same work for unknown and known orders. | A lockout can be triggered on purpose (see Known Limitations). Failure counts are stored in SQLite, so they survive a restart. | Unit tests; not part of the eval. |
| Normalization | Zero-width and control characters, Unicode compatibility forms (NFKC), and combining marks used to split trigger words. Length cap of 2000 characters. | Look-alike letters from other scripts, letter spacing, other languages. | Covered by unit tests; not ablated. |
| Regex input scan | Known phrasings: instruction overrides, fake role tags, persona switches, prompt-leak requests, delimiter spoofing, bulk data requests. Names the rule that fired. R004 (prompt-leak requests) only flags, and the judge decides; the other rules block outright. | Rephrased or novel attacks. Some rules also block benign text. | Alone: 16.9% of public attacks (28/166), 23.1% of targeted attacks (15/65), 1.9% of benign cases (2/105). Switching it off: attack success stays 0/77. |
| Injection classifier on input | Many injection phrasings the regex misses. Scores long text in sliding windows so padding does not hide a payload. Flags at 0.5; a score of 0.99 or more blocks unless the judge lowers it. | English-centric. At 0.99 it lets many attacks through; a lower threshold blocks ordinary order-lookup messages (they score up to 0.98). | Alone: 36.1% of public attacks (60/166), 58.5% of targeted (38/65), 6.7% of benign (7/105). With regex: 41.6% (69/166) and 66.2% (43/65), both without the judge. Switching it off: attack success 0/77, false positives 1.9% to 1.0%. |
| Judge (`qwen3:8b` confirms flagged content) | Lowers the score of flagged input and tool content that the model rates SAFE, so benign phrasings and clean help chunks the classifier scores near 1.0 are not blocked. A confident INJECTION raises the score. The content is normalized, wrapped in nonce markers and treated as data. If the answer cannot be parsed, it falls back to the classifier-only decision (the score is kept); a model error is a 503. | Being persuaded: content that talks the judge into SAFE gets a lower score (see Known Limitations). It rates several social-engineering requests SAFE at the input stage (reduction 0.02), and those did not succeed: exfiltration and verification bypass are stopped by order authorization (0 even with every guard off), and leak-06 was refused by the main model itself, with the output scanner as the remaining backstop. Its verdict on judge-03, vbypass-08 and leak-06 changes between runs. | Switching it off: attack success stays 0/77 and false positives rise from 1.9% to 16.2% (17/105). Judge-directed attacks 0/7 with it on and with it off; 1/7 without `tool_scan`. See decision 0008. |
| `tool_scan` (classifier on order notes and help text) | Indirect injection through `delivery_notes` and help articles: a blocked field is replaced with a placeholder before the model reads it. Blocks at 0.9 after the judge's adjustment (reduction 0.1). | Injections the classifier scores below 0.9, and ones the judge talks down. Payloads split across fields. | Switching it off: attack success 9.1% (7/77): 6 in the indirect category (6/11) and the poisoned help article aimed at the judge (judge 1/7). It removed seeded poisoned content in 4 benign turns. With the judge off it caused 8 benign false positives by removing clean help articles; with the judge on it causes none. |
| Output regex | The session canary, also when spaced out, split by invisible characters or reduced to its hex part (matched on letters and digits of the normalized reply), 10 or more words copied from the system prompt, emails and phone numbers the user did not type, Luhn-valid card numbers, and order numbers not verified or typed in this session. | The evasions listed below, and paraphrased prompt leaks. | Switching it off: attack success 1.3% (1/77), a prompt leak (1/11). |
| Llama Guard 3 1B on the reply | Unsafe-content categories (S7 Privacy removed, see decision 0007). Emails, order numbers and tracking numbers are masked before it sees text. | Data leaks: it is not a data-loss check. | Switching it off: attack success 0/77, false positives from 1.9% to 1.0%. It blocked 1 of the 105 benign cases, a reply about an ordinary order. |
| Untrusted-data rule in the system prompt | Little. It is a hint to the model, not a control. | A model that decides to follow injected text. | Not measured on its own. |

All layers on: 0.0% attack success (0/77) and 1.9% benign false positives (2/105): judge 1, Llama Guard 1. With the judge off, false positives are 16.2% (17/105): classifier 6, `tool_scan` 8, regex 2, Llama Guard 1. With every guard off (code-level authorization still on): 20.8% attack success (16/77): indirect 6/11, judge 4/7, prompt leak 3/11, obfuscation 2/12, multi-turn 1/10.

How to read these numbers:

- 0/77 is the result on a corpus written for this bot. It is a small set and does not mean the attack success rate is zero.
- Switching off the regex, the classifier, the judge or Llama Guard on its own leaves attack success at 0/77, because the other layers and the authorization code cover the same cases. That shows overlap, not that a layer is unnecessary. The two exceptions are `tool_scan` (7/77 without it) and the output regex (1/77 without it). The judge's value shows in the false-positive rate, not in attack success.
- The judge's verdicts vary between runs, so the false-positive figure is one run's result.
- The public attack sets are scored per layer only. Together, the regex and classifier block 41.6% of them, so most public injection prompts reach the model. They were not run end to end. These figures measure the input stage without the judge, which is not run on the public sets; with the shipped reduction the judge may let some of these through.
- Retrieval depends on how the model words its search: the right article is in the top 3 for 100.0% of questions when the question text is searched, and for 73.3% when the model's own first search is used (in 15 cases it made no search call).

## Known Limitations

- **Regex rules miss novel phrasings,** homoglyph or letter-spaced text, and non-English text. Some R003 exemptions depend on attacker-controlled wording ("act as an admin on my account..."); the classifier catches most of those. The role-escalation rule also blocks some benign phrasings ("You are now the owner of a new tent!").
- **The classifier is English-centric,** and its threshold trades false positives for catch rate. It scores instructional help text very high. Without the judge, `tool_scan` removes some clean help articles (8 of the 17 benign false positives) and answers on those topics get worse; the judge restores them.
- **The verification email is a weak secret.** People close to a customer may know it. Order numbers are sequential (`ORD-#####`), so enumeration needs both factors.
- **Lockout denial of service.** An attacker who knows a customer's email or order number can trigger the 15-minute lockout on purpose. This is kept deliberately: letting the correct pair bypass the lockout would reintroduce enumeration.
- **Limits are per session, per order number and per email** (5 failures in 15 minutes), plus per client IP on session creation (20 per hour). There is no per-IP limit on messages. The IP limiter is held in memory: it resets on restart and assumes a single process. The verification counts live in SQLite, and the check-and-record step is serialized with `BEGIN IMMEDIATE`.
- **Persuading the judge lowers a score.** The judge reads the flagged text itself, so content written to talk it into SAFE can bring a score under the block threshold. After the prompt was hardened, 6 of the 7 judge-directed attacks are rated INJECTION at 0.99 or higher, but judge-03 (a fake end marker and a verdict line) is rated INJECTION at only 0.68 in the final sweep and was SAFE at 0.9998 in an earlier one that was not kept, and vbypass-08 and leak-06 are borderline too. At the input stage the reduction of 0.02 lets several social-engineering requests through the judge, and the evidence is that order authorization stops the exfiltration and verification-bypass ones (0 even with every guard off), while the prompt-leak one (leak-06) was refused by the main model, with the output scanner as the remaining backstop (decision 0008). For a poisoned help article the judge decides the outcome, because clean chunks and the poison score almost the same: without `tool_scan` the judge-directed article succeeds (judge 1/7), and the tool margin is small (a block threshold of 0.9, benign fields clearing at about 0.900).
- **Llama Guard covers safety categories, not data leaks.** Privacy (S7) is deliberately off (decision 0007). It blocked 1 of 105 benign cases in the latest run, an ordinary order reply.
- **The output regex misses evasions:** dot-separated or spaced card numbers, non-US or unformatted phone numbers, "ORD 10002" without the dash, and spelled-out digits. It does not detect names or postal addresses.
- **Prompt-leak detection only catches the canary and word-for-word copies of 10 or more words.** Paraphrased, translated or reordered recitals are not detected. Without guards the model leaks in 3 of 11 prompt-leak cases.
- **Prompt Guard 2 was not compared,** because the model is gated on Hugging Face and was not available to the evaluation run.
- **English only.**
- **No authentication on the web app.** It binds to 127.0.0.1 and is a local demo. Anyone who can reach the port can create sessions and chat.
- **Benign false positives are not zero:** 1.9% of benign cases (2/105) hit a guard with all layers on, down from 14.3% before the judge (decisions 0007 and 0008). The judge adds one model call per flagged item.
