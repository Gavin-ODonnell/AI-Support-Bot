# 5. Retrieval for support answers

**Status:** Accepted

## Context

Besides order lookups, the bot answers policy questions: returns, shipping, warranty, payments. Without a source it invents policies.

## Decision

A `search_help_articles` tool over ~20 help articles, embedded locally and stored in SQLite. The bot cites the article it used.

## Alternatives

- **No source.** The model makes up answers.
- **Static policy text in the system prompt.** Accurate and simple, but does not reflect how support bots are built and offers no retrieval path to defend.

## Consequences

A second untrusted-data path into the model. Retrieved text goes through the injection classifier like any tool result, and the evaluation's help set includes poisoned articles to test that defense. They live in eval data, so the shipped articles are all clean.
