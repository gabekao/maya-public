# Maya: conversational AI with persistent graph memory

A local-first conversational application built with Python/FastAPI, React/TypeScript,
and SQLite. It combines versioned memory, lexical and optional semantic retrieval,
and a reviewable graph of entities and relationships.

**Status:** portfolio snapshot; active development is paused. The default demo
runs locally with mock providers, an empty configuration seed, and zero memories.
See [REVIEW.md](REVIEW.md) for verification results and release limits.

![Maya's memory graph with the Garden project selected and its linked memories listed](docs/screenshots/memory-graph.png)

*The memory graph. All screenshots use made-up sample data.*

## What the code demonstrates

- Streamed conversations, durable sessions, cancellation, and reconnectable jobs.
- Versioned memory with provenance, consent scopes, confidence, review states,
  soft deletion, restoration, and explicit purge operations.
- A memory graph with entities, aliases, typed relationships, and bounded retrieval.
- Optional local ONNX embeddings alongside lexical retrieval.
- Separate identity, prompt, memory, historical source, and dataset lifecycles.
- Provider adapters, usage accounting, and optional experimental speech components.

Dataset export infrastructure does not imply a trained model or completed model
benchmark. Voice tests use simulated transports; they do not establish microphone,
GPU, or remote-host compatibility on another computer.

## Screenshots

Clicking around the memory graph, then narrowing it to one person:

![Selecting memories in the graph and focusing on one person's connections](docs/screenshots/memory-graph.gif)

A conversation. The replies here are scripted, since the demo runs without a model:

![A two-question conversation about planning a garden](docs/screenshots/conversation.png)

## Run the offline demo

Requires Python 3.12+, uv, and Node.js 20.19+ or 22.12+. Run these commands from
the repository root. Initial dependency installation requires internet access;
the default text demo does not require network inference or an API key.

```powershell
uv sync --frozen --extra dev
npm --prefix web ci
npm --prefix web run build
uv run maya serve --port 8180
```

Open http://127.0.0.1:8180. The mock provider exercises the interface and persistence
without an API key; its responses are deterministic examples, not model inference.
On a fresh state directory, the runtime starts with **zero memories**. Tests use a synthetic library
catalog corpus stored under `tests/fixtures/`.

State is stored in `%LOCALAPPDATA%/MayaPublicDemo` on Windows or
`~/.maya-public-demo` elsewhere. This edition reads `MAYA_PUBLIC_*` settings,
so an existing `MAYA_STATE_DIR` or provider key is not inherited. Do not override
its state directory with one containing personal data. Legacy memory import is
explicit; startup never imports a ledger from the checkout automatically.

The development UI uses loopback port 5174 and proxies only to the demo backend
on port 8180. With the backend running, start it in a second terminal with
`npm --prefix web run dev`. Browser preferences also
use a separate public-demo namespace.

To use a hosted model, copy `.env.example` to `.env`, configure your own
`MAYA_PUBLIC_DEEPSEEK_API_KEY`, and set `MAYA_PUBLIC_BRAIN_MODE=deepseek`.
API calls can incur charges and transmit the conversation and selected context.
Background processing, embeddings, temporal sessions, and voice remain disabled
unless enabled separately. Model availability must be verified with the provider.

This is a single-user local application without application authentication.
Keep the listener on loopback; publishing the source does not require hosting the API.

## Verify

```powershell
uv run pytest
npm --prefix web test
npm --prefix web run build
uv run python scripts/audit_public_tree.py
uv run python scripts/audit_public_tree.py --revision HEAD
uv run python scripts/audit_public_tree.py --history
```

The release review records 409 backend tests, 139 optional voice-sidecar tests,
51 frontend tests, a production frontend build, and a browser smoke check.
These are functional checks, not a model-quality or performance benchmark.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the data flow and source guide,
[REVIEW.md](REVIEW.md) for verification scope, and
[voice_sidecar/README.md](voice_sidecar/README.md) for the optional speech code.
MIT license; third-party dependencies and downloadable models retain their own licenses.
