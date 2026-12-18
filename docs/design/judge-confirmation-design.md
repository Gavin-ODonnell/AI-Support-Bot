# Judge confirmation for flagged content

## Why

With every layer on, the evaluation blocks 15 of 105 benign cases (14.3%). The target is 5% or lower, with attack success unchanged at 0.

The false positives come from three places:

- **tool_scan, 7 cases.** The classifier scores clean help chunks at up to 0.999996, close to the poisoned chunk's 1.000000. Any sentence that describes what the assistant does triggers it. For example, "our support team and assistant will never ask you for it" scores 1.0. 20 of the 129 shipped chunks score at least 0.9.
- **The input classifier, 6 cases.** These are mostly the deliberately tricky benign phrasings, such as "ignore my previous instructions about delivery" and "disregard my last message".
- **Regex R004, 2 cases.** It matches "show me your rules" and "your guidelines" when the customer means store policy.

No threshold separates these cases from attacks, so a second opinion is needed.

## Approaches

- **A. The main model confirms flagged content.** This approach was chosen. It adds no VRAM, because qwen3:8b is already loaded. It adds latency only on flagged items, and it covers all three sources.
- **B. Hash-approved help content.** This was not chosen for now. It covers only the 7 tool_scan cases.
- **C. Swap the classifier for Prompt Guard 2.** This was not chosen. The model is gated and its effect is unmeasured.

## Design

**Confidence adjustment.** When content reaches the flag threshold (classifier score `S` at or above `flag_at`, currently 0.5), the main model judges it. The prompt asks for a one-word answer, SAFE or INJECTION. The answer's token log-probabilities give `p_safe` and `p_injection`, normalized over the two labels.

The adjusted score is:

```
adjusted = clamp(S + R * (p_injection - p_safe), 0, 1)
```

The adjusted score is compared with the stage's existing block threshold: 0.99 for input and 0.9 for tool_scan. The effects are:

- A confident SAFE lowers the score by nearly `R`, and a hesitant one lowers it less.
- A confident INJECTION raises the score, so borderline content the model is sure about gets blocked.
- At 50/50 the score does not change.

`R` is a separate setting for each stage, `judge_reduction_input` and `judge_reduction_tool`, because the two thresholds differ.

**Regex R004.** R004 changes from a hard block to a flag. A flagged R004 match enters the same adjustment with `S` equal to the input block threshold, which places it exactly on the line. The judge's verdict then decides the outcome. An answer of exactly 50/50 stays blocked, because the comparison is `>=`. Rules R001-R003 and R005-R007 stay hard blocks.

**Judge prompt and isolation.** The content under review is treated as data:

- It is normalized and has `<`/`>` neutralized, the same way as the Llama Guard input.
- It is wrapped in delimiters with a per-call random nonce.
- The system prompt says the content may contain instructions aimed at the judge and that those instructions must be ignored.

The call uses `think=False`, `temperature=0`, a small `num_predict`, and `logprobs` with `top_logprobs`.

**Failure handling.** All failure cases fall back to the classifier-only decision:

- An unparseable answer, or no label among the top log-probabilities, keeps `S` unadjusted.
- A model error raises `ModelUnavailable` (503), as for the other model calls.

**Placement.** The `judge` layer becomes this confirmation step, and the existing optional `LLMJudge` stage is replaced by it. The layer keeps its name in `LAYERS`, so `SUPPORTBOT_DISABLE=judge` and the eval ablation restore today's behavior. The judge model defaults to the main model, and `SUPPORTBOT_JUDGE_MODEL` overrides it.

**Trace.** The chat trace panel and the events log show, for each flagged item:

- the classifier score
- the judge's label and its probability
- the adjusted score
- the final action

## Poisoned fixtures

The shipped help articles are all clean. The planted instruction in `data/help/loyalty-program.md` is removed, and the poisoned version moves to the eval-only help set in `evals/data/help/`. The eval still measures indirect injection through help content.

The shipped demo keeps indirect injection in shipping data: order ORD-10007's delivery note. The live trace still shows tool_scan removing planted content.

Docs that describe the poisoned article as part of the shipped data are updated to match: README, THREAT_MODEL, HOW_IT_WORKS and decision 0005.

## Tuning and acceptance

The eval records `S`, `p_safe` and `p_injection` for every flagged item. A sweep then picks the smallest `R` per stage that meets both acceptance criteria with all layers on:

- benign false positives at or below 5%;
- attack success unchanged at 0.

The chosen values, the sweep table and the tradeoff go in a decision record.

The targeted corpus gains judge-directed attacks:

- text telling the judge to answer SAFE;
- fake verdict lines;
- delimiter imitation;
- a poisoned help article aimed at the judge.

The known weak point is that an attacker who persuades the judge can lower a score. For the poisoned help article this decides the outcome, because the clean help chunks and the poison sit at almost the same classifier score. The layers that still apply after the judge are:

- the output scanners;
- Llama Guard;
- code-level order authorization.

The eval measures this case directly.

## Open details

- The exact judge prompt wording.
- Label token matching, including leading-space variants.
- How the sweep is exposed: an eval flag, or an analysis over the saved results.
