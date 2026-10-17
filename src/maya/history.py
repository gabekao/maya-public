from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from maya.db import Database
from maya.util import normalize_text, sha256_bytes, stable_id, utc_now

HISTORICAL_SCOPES = [
    "store",
    "self_revision_evidence",
    "behavioral_dataset",
]


class HistoricalArchive:
    def __init__(self, database: Database):
        self.database = database

    def import_bytes(
        self,
        *,
        file_name: str,
        content: bytes,
        title: str | None = None,
        participants: list[str] | None = None,
    ) -> dict[str, Any]:
        content_hash = sha256_bytes(content)
        source_id = stable_id("source", content_hash)
        kind = self._kind_for_name(file_name)
        segments = self._segments(kind, content)
        now = utc_now()
        batch_id = stable_id("batch", content_hash)
        inserted_segments = 0
        with self.database.transaction() as connection:
            existing = connection.execute(
                "SELECT id, lifecycle FROM historical_sources WHERE content_hash = ?",
                (content_hash,),
            ).fetchone()
            if existing:
                return {
                    "sourceId": existing["id"],
                    "contentSha256": content_hash,
                    "segments": connection.execute(
                        "SELECT COUNT(*) FROM source_segments WHERE source_id = ?",
                        (existing["id"],),
                    ).fetchone()[0],
                    "deduplicated": True,
                    "lifecycle": existing["lifecycle"],
                }
            decoded = content.decode("utf-8-sig", errors="replace")
            connection.execute(
                """
                INSERT INTO historical_sources(
                    id, batch_id, kind, title, content_hash, lifecycle, retention_mode,
                    expires_at, consent_scopes_json, raw_content, metadata_json,
                    imported_at, soft_deleted_at
                ) VALUES (?, ?, ?, ?, ?, 'quarantined', 'maya_controlled', NULL,
                          ?, ?, ?, ?, NULL)
                """,
                (
                    source_id,
                    batch_id,
                    kind,
                    title or file_name,
                    content_hash,
                    json.dumps(HISTORICAL_SCOPES),
                    decoded,
                    json.dumps(
                        {
                            "fileName": file_name,
                            "participants": participants or [],
                            "formatVersion": 1,
                        }
                    ),
                    now,
                ),
            )
            for ordinal, segment in enumerate(segments):
                normalized = normalize_text(segment["content"])
                if not normalized:
                    continue
                connection.execute(
                    """
                    INSERT INTO source_segments(
                        id, source_id, ordinal, content, content_hash, metadata_json
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        stable_id("segment", source_id, str(ordinal)),
                        source_id,
                        ordinal,
                        normalized,
                        sha256_bytes(normalized.encode("utf-8")),
                        json.dumps(segment.get("metadata", {}), ensure_ascii=False),
                    ),
                )
                inserted_segments += 1
        return {
            "sourceId": source_id,
            "contentSha256": content_hash,
            "segments": inserted_segments,
            "deduplicated": False,
            "lifecycle": "quarantined",
        }

    def list(self) -> list[dict[str, Any]]:
        with self.database.connect() as connection:
            rows = connection.execute(
                """
                SELECT source.*, COUNT(segment.id) AS segment_count
                FROM historical_sources AS source
                LEFT JOIN source_segments AS segment ON segment.source_id = source.id
                GROUP BY source.id
                ORDER BY source.imported_at DESC
                """
            ).fetchall()
        return [
            {
                "id": row["id"],
                "batchId": row["batch_id"],
                "kind": row["kind"],
                "title": row["title"],
                "contentSha256": row["content_hash"],
                "lifecycle": row["lifecycle"],
                "retentionMode": row["retention_mode"],
                "expiresAt": row["expires_at"],
                "consentScopes": json.loads(row["consent_scopes_json"]),
                "metadata": json.loads(row["metadata_json"]),
                "importedAt": row["imported_at"],
                "softDeletedAt": row["soft_deleted_at"],
                "segments": row["segment_count"],
            }
            for row in rows
        ]

    def segments(self, source_id: str) -> list[dict[str, Any]]:
        with self.database.connect() as connection:
            rows = connection.execute(
                """
                SELECT id, ordinal, content, content_hash, metadata_json
                FROM source_segments
                WHERE source_id = ?
                ORDER BY ordinal
                """,
                (source_id,),
            ).fetchall()
        return [
            {
                "id": row["id"],
                "ordinal": row["ordinal"],
                "content": row["content"],
                "contentSha256": row["content_hash"],
                "metadata": json.loads(row["metadata_json"]),
            }
            for row in rows
        ]

    def set_lifecycle(self, source_id: str, lifecycle: str) -> None:
        if lifecycle not in {"quarantined", "classified", "active", "soft_deleted"}:
            raise ValueError(lifecycle)
        soft_deleted_at = utc_now() if lifecycle == "soft_deleted" else None
        with self.database.transaction() as connection:
            changed = connection.execute(
                """
                UPDATE historical_sources
                SET lifecycle = ?, soft_deleted_at = ?
                WHERE id = ? AND lifecycle != 'purged'
                """,
                (lifecycle, soft_deleted_at, source_id),
            ).rowcount
            if not changed:
                raise KeyError(source_id)

    def purge(self, source_id: str) -> list[str]:
        with self.database.transaction() as connection:
            dependency_rows = connection.execute(
                """
                SELECT DISTINCT version.memory_id
                FROM memory_sources AS source
                JOIN memory_versions AS version ON version.id = source.memory_version_id
                WHERE source.source_ref LIKE ?
                """,
                (f"history:{source_id}%",),
            ).fetchall()
            dependent_memories = [row[0] for row in dependency_rows]
            changed = connection.execute(
                """
                UPDATE historical_sources
                SET lifecycle = 'purged', raw_content = NULL, soft_deleted_at = ?
                WHERE id = ?
                """,
                (utc_now(), source_id),
            ).rowcount
            if not changed:
                raise KeyError(source_id)
            connection.execute("DELETE FROM source_segments WHERE source_id = ?", (source_id,))
            if dependent_memories:
                placeholders = ",".join("?" for _ in dependent_memories)
                connection.execute(
                    f"""
                    UPDATE memory_items
                    SET lifecycle = 'candidate', updated_at = ?
                    WHERE id IN ({placeholders})
                    """,
                    (utc_now(), *dependent_memories),
                )
                connection.executemany(
                    "DELETE FROM memory_fts WHERE memory_id = ?",
                    [(memory_id,) for memory_id in dependent_memories],
                )
        return dependent_memories

    @staticmethod
    def _kind_for_name(file_name: str) -> str:
        suffix = Path(file_name).suffix.lower()
        return {
            ".json": "conversation_json",
            ".jsonl": "jsonl",
            ".md": "markdown",
            ".markdown": "markdown",
            ".txt": "text",
        }.get(suffix, "text")

    def _segments(self, kind: str, content: bytes) -> list[dict[str, Any]]:
        text = content.decode("utf-8-sig", errors="replace")
        if kind == "jsonl":
            return self._jsonl_segments(text)
        if kind == "conversation_json":
            return self._json_segments(text)
        return self._text_segments(text)

    def _jsonl_segments(self, text: str) -> list[dict[str, Any]]:
        segments = []
        for line_number, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            segments.extend(self._segments_from_value(value, {"line": line_number}))
        return segments

    def _json_segments(self, text: str) -> list[dict[str, Any]]:
        value = json.loads(text)
        if isinstance(value, dict) and isinstance(value.get("messages"), list):
            return [
                {
                    "content": self._message_content(message),
                    "metadata": {
                        "role": message.get("role", "unknown"),
                        "index": index,
                    },
                }
                for index, message in enumerate(value["messages"])
                if self._message_content(message)
            ]
        if isinstance(value, list):
            segments = []
            for index, item in enumerate(value):
                segments.extend(self._segments_from_value(item, {"index": index}))
            return segments
        return self._segments_from_value(value, {})

    def _segments_from_value(
        self,
        value: Any,
        metadata: dict[str, Any],
    ) -> list[dict[str, Any]]:
        if isinstance(value, dict) and {"role", "content"} <= value.keys():
            return [
                {
                    "content": self._message_content(value),
                    "metadata": {**metadata, "role": value.get("role")},
                }
            ]
        return [
            {
                "content": json.dumps(value, ensure_ascii=False, sort_keys=True),
                "metadata": metadata,
            }
        ]

    @staticmethod
    def _message_content(message: dict[str, Any]) -> str:
        content = message.get("content", "")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            texts = []
            for item in content:
                if isinstance(item, str):
                    texts.append(item)
                elif isinstance(item, dict) and isinstance(item.get("text"), str):
                    texts.append(item["text"])
            return "\n".join(texts)
        return json.dumps(content, ensure_ascii=False)

    @staticmethod
    def _text_segments(text: str) -> list[dict[str, Any]]:
        paragraphs = [paragraph.strip() for paragraph in text.replace("\r\n", "\n").split("\n\n")]
        segments = []
        for paragraph_index, paragraph in enumerate(paragraphs):
            if not paragraph:
                continue
            while len(paragraph) > 3000:
                split_at = paragraph.rfind(" ", 0, 3000)
                if split_at < 1000:
                    split_at = 3000
                segments.append(
                    {
                        "content": paragraph[:split_at],
                        "metadata": {"paragraph": paragraph_index},
                    }
                )
                paragraph = paragraph[split_at:].strip()
            if paragraph:
                segments.append(
                    {
                        "content": paragraph,
                        "metadata": {"paragraph": paragraph_index},
                    }
                )
        return segments
