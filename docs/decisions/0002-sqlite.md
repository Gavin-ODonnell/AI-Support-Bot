# 2. SQLite for all storage

**Status:** Accepted

## Context

The app stores fake orders, chat sessions, verification attempts, a per-stage event log, and about 100 embedded help-article chunks. The repo should run on a fresh clone with no services to install.

## Decision

SQLite, with embeddings stored as blobs and searched by brute-force cosine similarity.

## Alternatives

- **PostgreSQL + pgvector.** Production-grade, but adds a server to install for no benefit at this data size.
- **MaluDB.** A PostgreSQL extension for AI memory with provenance and bitemporal tracking. Public alpha, Ubuntu-only, and built for knowledge governance rather than transactional order data.
- **Dedicated vector database.** Unnecessary for ~100 vectors.

## Consequences

Zero setup. If the help corpus grew to many thousands of chunks, `sqlite-vec` or pgvector would be the next step.
