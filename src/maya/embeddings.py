from __future__ import annotations

import hashlib
import sqlite3
import threading
from collections.abc import Iterable, Mapping
from contextlib import closing
from pathlib import Path
from time import monotonic
from typing import Any

from maya.db import Database
from maya.util import sha256_bytes, sha256_text, stable_id, utc_now

# FastEmbed's public model name resolves to this quantized ONNX repository. Both
# the repository revision and the model artifact are pinned so a moving upstream
# branch cannot silently change Maya's derived retrieval index.
MODEL_ENGINE = "fastembed-onnxruntime-cpu"
MODEL_NAME = "BAAI/bge-small-en-v1.5"
MODEL_SOURCE_REPOSITORY = "qdrant/bge-small-en-v1.5-onnx-q"
MODEL_REVISION = "52398278842ec682c6f32300af41344b1c0b0bb2"
MODEL_ARTIFACT = "model_optimized.onnx"
MODEL_ARTIFACT_SHA256 = (
    "51f1bd0addd6e859e42c2c8021a5e5461385bb676a649f4b269aa445449f2431"
)
MODEL_DIMENSIONS = 384
MODEL_DTYPE = "float32-le"
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
MODEL_ID = stable_id(
    "embmodel",
    MODEL_ENGINE,
    MODEL_NAME,
    MODEL_REVISION,
    MODEL_ARTIFACT_SHA256,
)

_SNAPSHOT_ALLOW_PATTERNS = (
    "config.json",
    MODEL_ARTIFACT,
    "ort_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.txt",
)
_SQL_CHUNK_SIZE = 400


class EmbeddingService:
    """Optional local semantic index for governed, version-pinned memory.

    Construction and ``status()`` never import FastEmbed, load ONNX Runtime, or
    access the network. ``backfill()`` and ``preload()`` are the only entry
    points which may initialize/download the model. Consequently ``rank()`` is
    safe on the conversation path: before background initialization it returns
    an empty list and lexical retrieval remains available.
    """

    def __init__(
        self,
        database: Database,
        state_dir: Path | None = None,
        *,
        cache_dir: Path | None = None,
        allow_download: bool = True,
    ):
        if state_dir is not None and cache_dir is not None:
            raise ValueError("Pass state_dir or cache_dir, not both.")
        self.database = database
        self.cache_dir = (
            Path(cache_dir)
            if cache_dir is not None
            else Path(state_dir or database.path.parent) / "models" / "fastembed"
        )
        self.allow_download = allow_download

        self._load_lock = threading.Lock()
        self._inference_lock = threading.Lock()
        self._model: Any | None = None
        self._load_state = "not_loaded"
        self._last_error: str | None = None
        self._last_backfill: dict[str, Any] | None = None

    def status(self) -> dict[str, Any]:
        """Return local model and derived-index state without loading the model."""

        counts = {
            "eligibleVersions": 0,
            "indexedEligibleVersions": 0,
            "missingEligibleVersions": 0,
            "storedVectors": 0,
        }
        database_error: str | None = None
        try:
            eligible = self._resolve_memories(None)
            eligible_versions = [item["memoryVersionId"] for item in eligible]
            indexed = self._stored_embedding_metadata(eligible_versions)
            with closing(self.database.connect()) as connection:
                stored_vectors = int(
                    connection.execute(
                        """
                        SELECT COUNT(*)
                        FROM memory_version_embeddings
                        WHERE model_id = ?
                        """,
                        (MODEL_ID,),
                    ).fetchone()[0]
                )
            current = sum(
                1
                for item in eligible
                if self._metadata_is_current(
                    indexed.get(item["memoryVersionId"]),
                    item["contentHash"],
                )
            )
            counts = {
                "eligibleVersions": len(eligible),
                "indexedEligibleVersions": current,
                "missingEligibleVersions": len(eligible) - current,
                "storedVectors": stored_vectors,
            }
        except Exception as error:
            database_error = self._format_error(error)

        # Do not make runtime inspection wait behind a first-time background
        # download/model load. These fields are diagnostic snapshots, so a
        # slightly stale read is preferable to adding seconds of request
        # latency.
        if self._load_lock.acquire(blocking=False):
            try:
                load_state = self._load_state
                last_error = self._last_error
                loaded = self._model is not None
            finally:
                self._load_lock.release()
        else:
            load_state = "loading"
            last_error = self._last_error
            loaded = False
        return {
            "modelId": MODEL_ID,
            "engine": MODEL_ENGINE,
            "modelName": MODEL_NAME,
            "modelRevision": MODEL_REVISION,
            "artifactSha256": MODEL_ARTIFACT_SHA256,
            "dimensions": MODEL_DIMENSIONS,
            "dtype": MODEL_DTYPE,
            "normalized": True,
            "cacheDir": str(self.cache_dir),
            "allowDownload": self.allow_download,
            "loadState": load_state,
            "loaded": loaded,
            "available": loaded and load_state == "ready",
            "lastError": last_error,
            "databaseError": database_error,
            **counts,
            "lastBackfill": self._last_backfill,
        }

    def preload(self) -> dict[str, Any]:
        """Initialize the pinned CPU model outside the conversation path."""

        started = monotonic()
        try:
            self._register_model()
            model = self._load_model()
        except Exception as error:
            self._mark_unavailable(error)
            return {
                "modelId": MODEL_ID,
                "outcome": "unavailable",
                "available": False,
                "error": self._format_error(error),
                "durationMs": round((monotonic() - started) * 1_000),
            }
        return {
            "modelId": MODEL_ID,
            "outcome": "ready" if model is not None else "unavailable",
            "available": model is not None,
            "error": self._last_error,
            "durationMs": round((monotonic() - started) * 1_000),
        }

    def backfill(
        self,
        memories: Iterable[Mapping[str, Any]] | None = None,
        *,
        batch_size: int = 128,
    ) -> dict[str, Any]:
        """Embed missing current versions, doing inference before a short write.

        ``memories`` may contain normal MemoryService records (``id`` and
        ``currentVersionId``) or background records (``memoryId`` and
        ``memoryVersionId``). Caller content is intentionally ignored; immutable
        canonical content is reread from ``memory_versions`` before hashing and
        embedding.
        """

        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        started = monotonic()
        selected = 0
        embedded = 0
        skipped = 0
        try:
            self._register_model()
            eligible = self._resolve_memories(memories)
            metadata = self._stored_embedding_metadata(
                [item["memoryVersionId"] for item in eligible]
            )
            pending = [
                item
                for item in eligible
                if not self._metadata_is_current(
                    metadata.get(item["memoryVersionId"]),
                    item["contentHash"],
                )
            ][:batch_size]
            selected = len(pending)

            if not eligible:
                result = self._backfill_result(
                    outcome="noop",
                    selected=0,
                    embedded=0,
                    skipped=0,
                    started=started,
                    reason="no_eligible_memory_versions",
                )
                self._last_backfill = result
                return result

            # Load even when all vectors are current: a fresh process needs the
            # local ONNX session before conversational rank() can run.
            model = self._load_model()
            if model is None:
                result = self._backfill_result(
                    outcome="unavailable",
                    selected=selected,
                    embedded=0,
                    skipped=selected,
                    started=started,
                    error=self._last_error or "local embedding model unavailable",
                )
                self._last_backfill = result
                return result

            if not pending:
                result = self._backfill_result(
                    outcome="noop",
                    selected=0,
                    embedded=0,
                    skipped=0,
                    started=started,
                    reason="embedding_index_current",
                )
                self._last_backfill = result
                return result

            vectors = self._embed_passages(
                model,
                [str(item["content"]) for item in pending],
            )
            rows: list[tuple[str, str, bytes, str, float]] = []
            for item, vector in zip(pending, vectors, strict=False):
                vector_blob, vector_hash, l2_norm = self._serialize_vector(vector)
                rows.append(
                    (
                        str(item["memoryVersionId"]),
                        str(item["contentHash"]),
                        vector_blob,
                        vector_hash,
                        l2_norm,
                    )
                )
            skipped += len(pending) - len(rows)
            embedded = self._store_vectors(rows)
            skipped += len(rows) - embedded
            outcome = "completed" if embedded else "noop"
            result = self._backfill_result(
                outcome=outcome,
                selected=selected,
                embedded=embedded,
                skipped=skipped,
                started=started,
                reason=None if embedded else "versions_changed_during_embedding",
            )
        except Exception as error:
            self._record_error(error)
            result = self._backfill_result(
                outcome="unavailable",
                selected=selected,
                embedded=embedded,
                skipped=max(skipped, selected - embedded),
                started=started,
                error=self._format_error(error),
            )
        self._last_backfill = result
        return result

    def embed_query(self, query: str) -> Any | None:
        """Return one ephemeral normalized NumPy vector, without lazy loading."""

        normalized_query = query.strip()
        if not normalized_query:
            return None
        model = self._ready_model()
        if model is None:
            return None
        try:
            if not self._inference_lock.acquire(blocking=False):
                return None
            try:
                raw = next(
                    iter(model.query_embed(QUERY_INSTRUCTION + normalized_query)),
                    None,
                )
            finally:
                self._inference_lock.release()
            if raw is None:
                return None
            return self._normalized_array(raw)
        except Exception as error:
            self._record_error(error)
            return None

    def rank(
        self,
        query: str,
        eligible_memories: Iterable[Mapping[str, Any]] | None = None,
        *,
        limit: int = 24,
    ) -> list[dict[str, Any]]:
        """Exact cosine rank over eligible current versions.

        Stored and query vectors are normalized, so the matrix dot product is
        cosine similarity. This method never causes model initialization or a
        model download. Any local model, index, or database failure degrades to
        an empty semantic result.
        """

        if limit < 1 or not query.strip():
            return []
        model = self._ready_model()
        if model is None:
            return []
        try:
            query_vector = self.embed_query(query)
            if query_vector is None:
                return []
            eligible = self._resolve_memories(eligible_memories)
            if not eligible:
                return []
            by_version = {
                str(item["memoryVersionId"]): item
                for item in eligible
            }
            rows = self._stored_vector_rows(list(by_version))
            if not rows:
                return []

            import numpy as np

            vectors: list[Any] = []
            identities: list[tuple[str, str]] = []
            for row in rows:
                version_id = str(row["memory_version_id"])
                item = by_version.get(version_id)
                if item is None:
                    continue
                vector_blob = bytes(row["vector_blob"])
                if (
                    str(row["content_hash"]) != item["contentHash"]
                    or str(row["vector_hash"]) != sha256_bytes(vector_blob)
                    or int(row["dimensions"]) != MODEL_DIMENSIONS
                    or len(vector_blob) != MODEL_DIMENSIONS * 4
                ):
                    continue
                vector = np.frombuffer(vector_blob, dtype="<f4")
                if not np.all(np.isfinite(vector)):
                    continue
                vectors.append(vector)
                identities.append((str(item["memoryId"]), version_id))
            if not vectors:
                return []

            matrix = np.stack(vectors)
            scores = matrix @ query_vector
            ranked = sorted(
                (
                    (float(score), memory_id, version_id)
                    for score, (memory_id, version_id) in zip(
                        scores,
                        identities,
                        strict=True,
                    )
                ),
                key=lambda item: (-item[0], item[1], item[2]),
            )
            return [
                {
                    "memoryId": memory_id,
                    "memoryVersionId": version_id,
                    "score": score,
                }
                for score, memory_id, version_id in ranked[:limit]
            ]
        except Exception as error:
            self._record_error(error)
            return []

    def _load_model(self) -> Any | None:
        with self._load_lock:
            if self._model is not None:
                return self._model
            if self._load_state == "unavailable":
                return None
            self._load_state = "loading"
            try:
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                from fastembed import TextEmbedding
                from huggingface_hub import snapshot_download

                snapshot: str | None = None
                try:
                    snapshot = snapshot_download(
                        token=False,
                        repo_id=MODEL_SOURCE_REPOSITORY,
                        revision=MODEL_REVISION,
                        allow_patterns=list(_SNAPSHOT_ALLOW_PATTERNS),
                        cache_dir=str(self.cache_dir),
                        local_files_only=True,
                    )
                except Exception:
                    if not self.allow_download:
                        raise
                if snapshot is None:
                    snapshot = snapshot_download(
                        token=False,
                        repo_id=MODEL_SOURCE_REPOSITORY,
                        revision=MODEL_REVISION,
                        allow_patterns=list(_SNAPSHOT_ALLOW_PATTERNS),
                        cache_dir=str(self.cache_dir),
                        local_files_only=False,
                    )
                artifact = Path(snapshot) / MODEL_ARTIFACT
                artifact_hash = self._file_sha256(artifact)
                if artifact_hash != MODEL_ARTIFACT_SHA256:
                    raise ValueError(
                        "Pinned embedding artifact hash mismatch: "
                        f"expected {MODEL_ARTIFACT_SHA256}, got {artifact_hash}."
                    )

                # Passing the exact downloaded snapshot prevents FastEmbed from
                # resolving a mutable upstream model name on its own.
                model = TextEmbedding(
                    model_name=MODEL_NAME,
                    cache_dir=str(self.cache_dir),
                    providers=["CPUExecutionProvider"],
                    lazy_load=False,
                    specific_model_path=str(snapshot),
                )
                if int(model.embedding_size) != MODEL_DIMENSIONS:
                    raise ValueError(
                        "Unexpected embedding dimensions: "
                        f"expected {MODEL_DIMENSIONS}, got {model.embedding_size}."
                    )
                self._model = model
                self._load_state = "ready"
                self._last_error = None
                return model
            except Exception as error:
                self._model = None
                self._load_state = "unavailable"
                self._last_error = self._format_error(error)
                return None

    def _ready_model(self) -> Any | None:
        # A background first-load can spend seconds downloading and opening the
        # ONNX artifact. The conversation path must fall back immediately rather
        # than wait on that lock.
        if not self._load_lock.acquire(blocking=False):
            return None
        try:
            if self._load_state != "ready":
                return None
            return self._model
        finally:
            self._load_lock.release()

    def _register_model(self) -> None:
        now = utc_now()
        with self.database.transaction() as connection:
            existing = connection.execute(
                "SELECT * FROM memory_embedding_models WHERE id = ?",
                (MODEL_ID,),
            ).fetchone()
            expected = {
                "engine": MODEL_ENGINE,
                "model_name": MODEL_NAME,
                "model_revision": MODEL_REVISION,
                "artifact_hash": MODEL_ARTIFACT_SHA256,
                "dimensions": MODEL_DIMENSIONS,
                "dtype": MODEL_DTYPE,
                "normalized": 1,
                "query_instruction": QUERY_INSTRUCTION,
            }
            if existing is not None:
                mismatches = [
                    key
                    for key, value in expected.items()
                    if existing[key] != value
                ]
                if mismatches:
                    raise ValueError(
                        "Embedding model registry metadata mismatch for "
                        f"{MODEL_ID}: {', '.join(mismatches)}"
                    )
                if existing["lifecycle"] != "active":
                    connection.execute(
                        """
                        UPDATE memory_embedding_models
                        SET lifecycle = 'active'
                        WHERE id = ?
                        """,
                        (MODEL_ID,),
                    )
                return
            connection.execute(
                """
                INSERT INTO memory_embedding_models(
                    id, engine, model_name, model_revision, artifact_hash,
                    dimensions, dtype, normalized, query_instruction,
                    lifecycle, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?, 'active', ?)
                """,
                (
                    MODEL_ID,
                    MODEL_ENGINE,
                    MODEL_NAME,
                    MODEL_REVISION,
                    MODEL_ARTIFACT_SHA256,
                    MODEL_DIMENSIONS,
                    MODEL_DTYPE,
                    QUERY_INSTRUCTION,
                    now,
                ),
            )

    def _resolve_memories(
        self,
        memories: Iterable[Mapping[str, Any]] | None,
    ) -> list[dict[str, str]]:
        requested_ids: set[str] | None = None
        requested_versions: set[tuple[str, str]] | None = None
        ids_with_requested_versions: set[str] = set()
        if memories is not None:
            requested_ids = set()
            requested_versions = set()
            for memory in memories:
                memory_id = str(
                    memory.get("id") or memory.get("memoryId") or ""
                ).strip()
                version_id = str(
                    memory.get("currentVersionId")
                    or memory.get("memoryVersionId")
                    or ""
                ).strip()
                if not memory_id:
                    continue
                requested_ids.add(memory_id)
                if version_id:
                    requested_versions.add((memory_id, version_id))
                    ids_with_requested_versions.add(memory_id)

        with closing(self.database.connect()) as connection:
            rows = connection.execute(
                """
                SELECT item.id AS memory_id,
                       version.id AS memory_version_id,
                       version.content
                FROM memory_items AS item
                JOIN memory_versions AS version
                  ON version.id = item.current_version_id
                WHERE item.lifecycle = 'active'
                  AND EXISTS (
                      SELECT 1 FROM memory_consent AS consent
                      WHERE consent.memory_id = item.id
                        AND consent.scope = 'retrieve'
                  )
                  AND EXISTS (
                      SELECT 1 FROM memory_consent AS consent
                      WHERE consent.memory_id = item.id
                        AND consent.scope = 'external_prompt'
                  )
                  AND COALESCE(
                      (
                          SELECT review.review_state
                          FROM memory_reviews AS review
                          WHERE review.memory_id = item.id
                            AND review.memory_version_id = item.current_version_id
                          ORDER BY review.created_at DESC, review.rowid DESC
                          LIMIT 1
                      ),
                      'unreviewed'
                  ) NOT IN ('disputed', 'rejected')
                ORDER BY item.id
                """
            ).fetchall()

        resolved: list[dict[str, str]] = []
        for row in rows:
            memory_id = str(row["memory_id"])
            version_id = str(row["memory_version_id"])
            if requested_ids is not None and memory_id not in requested_ids:
                continue
            if (
                requested_versions
                and memory_id in ids_with_requested_versions
                and (memory_id, version_id) not in requested_versions
            ):
                continue
            content = str(row["content"])
            resolved.append(
                {
                    "memoryId": memory_id,
                    "memoryVersionId": version_id,
                    "content": content,
                    "contentHash": sha256_text(content),
                }
            )
        return resolved

    def _stored_embedding_metadata(
        self,
        version_ids: list[str],
    ) -> dict[str, sqlite3.Row]:
        if not version_ids:
            return {}
        result: dict[str, sqlite3.Row] = {}
        with closing(self.database.connect()) as connection:
            for chunk in self._chunks(version_ids):
                placeholders = ", ".join("?" for _ in chunk)
                rows = connection.execute(
                    f"""
                    SELECT memory_version_id, content_hash, dimensions,
                           length(vector_blob) AS vector_bytes
                    FROM memory_version_embeddings
                    WHERE model_id = ?
                      AND memory_version_id IN ({placeholders})
                    """,
                    (MODEL_ID, *chunk),
                ).fetchall()
                result.update(
                    (str(row["memory_version_id"]), row)
                    for row in rows
                )
        return result

    def _stored_vector_rows(self, version_ids: list[str]) -> list[sqlite3.Row]:
        result: list[sqlite3.Row] = []
        with closing(self.database.connect()) as connection:
            for chunk in self._chunks(version_ids):
                placeholders = ", ".join("?" for _ in chunk)
                result.extend(
                    connection.execute(
                        f"""
                        SELECT memory_version_id, content_hash, vector_blob,
                               vector_hash, dimensions, l2_norm
                        FROM memory_version_embeddings
                        WHERE model_id = ?
                          AND memory_version_id IN ({placeholders})
                        """,
                        (MODEL_ID, *chunk),
                    ).fetchall()
                )
        return result

    def _store_vectors(
        self,
        rows: list[tuple[str, str, bytes, str, float]],
    ) -> int:
        if not rows:
            return 0
        now = utc_now()
        stored = 0
        with self.database.transaction() as connection:
            for version_id, content_hash, vector_blob, vector_hash, l2_norm in rows:
                current = connection.execute(
                    """
                    SELECT version.content
                    FROM memory_items AS item
                    JOIN memory_versions AS version
                      ON version.id = item.current_version_id
                    WHERE version.id = ?
                      AND item.lifecycle = 'active'
                      AND EXISTS (
                          SELECT 1 FROM memory_consent AS consent
                          WHERE consent.memory_id = item.id
                            AND consent.scope = 'retrieve'
                      )
                      AND EXISTS (
                          SELECT 1 FROM memory_consent AS consent
                          WHERE consent.memory_id = item.id
                            AND consent.scope = 'external_prompt'
                      )
                      AND COALESCE(
                          (
                              SELECT review.review_state
                              FROM memory_reviews AS review
                              WHERE review.memory_id = item.id
                                AND review.memory_version_id = item.current_version_id
                              ORDER BY review.created_at DESC, review.rowid DESC
                              LIMIT 1
                          ),
                          'unreviewed'
                      ) NOT IN ('disputed', 'rejected')
                    """,
                    (version_id,),
                ).fetchone()
                if (
                    current is None
                    or sha256_text(str(current["content"])) != content_hash
                ):
                    continue
                connection.execute(
                    """
                    INSERT INTO memory_version_embeddings(
                        memory_version_id, model_id, content_hash, vector_blob,
                        vector_hash, dimensions, l2_norm, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(memory_version_id, model_id) DO UPDATE SET
                        content_hash = excluded.content_hash,
                        vector_blob = excluded.vector_blob,
                        vector_hash = excluded.vector_hash,
                        dimensions = excluded.dimensions,
                        l2_norm = excluded.l2_norm,
                        created_at = excluded.created_at
                    """,
                    (
                        version_id,
                        MODEL_ID,
                        content_hash,
                        vector_blob,
                        vector_hash,
                        MODEL_DIMENSIONS,
                        l2_norm,
                        now,
                    ),
                )
                stored += 1
        return stored

    def _embed_passages(self, model: Any, texts: list[str]) -> list[Any]:
        with self._inference_lock:
            raw_vectors = list(
                model.passage_embed(
                    texts,
                    batch_size=min(64, max(1, len(texts))),
                )
            )
        return [self._normalized_array(vector) for vector in raw_vectors]

    @staticmethod
    def _normalized_array(vector: Any) -> Any:
        import numpy as np

        result = np.asarray(vector, dtype=np.float32).reshape(-1)
        if result.size != MODEL_DIMENSIONS:
            raise ValueError(
                f"Expected {MODEL_DIMENSIONS} embedding dimensions, got {result.size}."
            )
        if not np.all(np.isfinite(result)):
            raise ValueError("Embedding contains a non-finite value.")
        norm = float(np.linalg.norm(result))
        if norm <= 0:
            raise ValueError("Embedding has zero length.")
        return (result / norm).astype("<f4", copy=False)

    @classmethod
    def _serialize_vector(cls, vector: Any) -> tuple[bytes, str, float]:
        import numpy as np

        normalized = cls._normalized_array(vector)
        vector_blob = normalized.tobytes(order="C")
        return (
            vector_blob,
            sha256_bytes(vector_blob),
            float(np.linalg.norm(normalized)),
        )

    @staticmethod
    def _metadata_is_current(
        row: sqlite3.Row | None,
        content_hash: str,
    ) -> bool:
        return bool(
            row is not None
            and str(row["content_hash"]) == content_hash
            and int(row["dimensions"]) == MODEL_DIMENSIONS
            and int(row["vector_bytes"]) == MODEL_DIMENSIONS * 4
        )

    @staticmethod
    def _chunks(values: list[str]) -> Iterable[list[str]]:
        unique = list(dict.fromkeys(values))
        for offset in range(0, len(unique), _SQL_CHUNK_SIZE):
            yield unique[offset : offset + _SQL_CHUNK_SIZE]

    @staticmethod
    def _file_sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            while chunk := handle.read(1024 * 1024):
                digest.update(chunk)
        return digest.hexdigest()

    def _record_error(self, error: BaseException) -> None:
        with self._load_lock:
            self._last_error = self._format_error(error)

    def _mark_unavailable(self, error: BaseException) -> None:
        with self._load_lock:
            self._model = None
            self._load_state = "unavailable"
            self._last_error = self._format_error(error)

    @staticmethod
    def _format_error(error: BaseException) -> str:
        return f"{type(error).__name__}: {error}"[:1_000]

    def _backfill_result(
        self,
        *,
        outcome: str,
        selected: int,
        embedded: int,
        skipped: int,
        started: float,
        reason: str | None = None,
        error: str | None = None,
    ) -> dict[str, Any]:
        result: dict[str, Any] = {
            "modelId": MODEL_ID,
            "outcome": outcome,
            "selected": selected,
            "embedded": embedded,
            "skipped": skipped,
            "available": self._ready_model() is not None,
            "durationMs": round((monotonic() - started) * 1_000),
        }
        if reason is not None:
            result["reason"] = reason
        if error is not None:
            result["error"] = error
        return result
