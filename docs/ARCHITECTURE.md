# Architecture

```mermaid
flowchart LR
  UI[React interface] --> API[FastAPI runtime]
  API --> Sessions[Sessions and generation jobs]
  Sessions --> Context[Context compiler]
  Context --> Identity[Versioned identity and prompt]
  Context --> Retrieval[Lexical / optional semantic retrieval]
  Retrieval --> Graph[Reviewed memory graph]
  Graph --> DB[(SQLite)]
  Identity --> DB
  Sessions --> DB
  Context --> Provider[Mock or configured provider]
  Provider --> UI
```

The identity seed is schema-validated configuration, not part of the memory graph.
The public seed deliberately has no personality facets. Main prompts have a separate
version history. Both are synthetic defaults in this edition.

Memory records retain source references, confidence, consent scopes, lifecycle,
and review state. Retrieval can use lexical search, local embeddings, accepted
aliases, and graph relationships. Importing a historical source does not automatically
promote it into accepted memory or a training dataset.

Conversation jobs and transcripts persist independently of a browser connection.
Background review, temporal activation, voice, and semantic retrieval are optional
subsystems. They are off in the public demo's default configuration.

The optional voice sidecar contains speech delivery, input processing, and transport
code. Its local/remote provisioning helpers are experimental and require explicit
configuration.

## Source guide

| Area | Starting points | Engineering focus |
| --- | --- | --- |
| API and runtime | `src/maya/api.py`, `src/maya/runtime.py` | HTTP endpoints, component initialization, and lifecycle coordination |
| Conversations | `src/maya/sessions.py`, `src/maya/generation.py` | Persisted sessions and generation jobs |
| Context and retrieval | `src/maya/context.py`, `src/maya/memory.py`, `src/maya/embeddings.py` | Context assembly, memory selection, and optional semantic search |
| Memory graph | `src/maya/graph.py`, `src/maya/graph_mapper.py` | Entities, typed edges, and reviewed mapping operations |
| Data lifecycle | `src/maya/history.py`, `src/maya/datasets.py`, `src/maya/revisions.py` | Source history, dataset releases, and version tracking |
| Browser UI | `web/src/` | React/TypeScript interface |
| Optional speech | `voice_sidecar/src/voice_sidecar/` | Separate speech service and delivery controls |
| Verification | `tests/`, `web/tests/`, `voice_sidecar/tests/` | Behavioral regression checks and synthetic fixtures |

## Deployment boundary

The backend and built frontend run as a single-user local application. SQLite
holds runtime data outside the checkout; the repository supplies schemas and demo
configuration. Hosted inference and optional speech services introduce separate
network and hardware dependencies. There is no application authentication, and
the demo is not intended to be exposed as a public API.
