# 6. Docker as an optional runtime

**Status:** Accepted

## Context

Development happens natively on Windows with Ollama installed on the host. People cloning the repo may be on any OS.

## Decision

Native setup is the primary path. A `Dockerfile` and `docker-compose.yml` (Ollama with GPU access, a one-shot `init` service that pulls models and seeds the database, and the app) are provided as an alternative, with `docker-compose.cpu.yml` as a CPU-only override that selects the `low` profile. Model weights and the database live in named volumes.

## Alternatives

- **Docker only.** Slows the development loop and complicates GPU access on Windows.
- **No Docker.** Leaves cloners to match Python and model setup by hand.

## Consequences

Two setup paths to keep working. The Docker files have been validated statically but not yet run end to end; the native path is the tested one.
