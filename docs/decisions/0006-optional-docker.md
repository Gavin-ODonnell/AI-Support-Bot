# 6. Docker as an optional runtime

**Status:** Accepted

## Context

Development happens natively on Windows with Ollama installed on the host. People cloning the repo may be on any OS.

## Decision

Native setup is the primary path. A `Dockerfile` and `docker-compose.yml` (app + Ollama with GPU access, plus a CPU-only variant) are provided as an alternative. Model weights and the database live in volumes.

## Alternatives

- **Docker only.** Slows the development loop and complicates GPU access on Windows.
- **No Docker.** Leaves cloners to match Python and model setup by hand.

## Consequences

Two setup paths to keep working. Docker files are only shipped after being tested end to end.
