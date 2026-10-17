from __future__ import annotations

from typing import Any

from maya.db import Database
from maya.util import sha256_text, stable_id, utc_now

DEFAULT_MAIN_PROMPT = """This is a synthetic demonstration of a conversational runtime.
No personal identity or memories are supplied. Use the configured identity and
reviewed memory records as context, preserving their provenance and uncertainty.
Report tool actions only when supported by an execution receipt."""


class MainPromptService:
    MIN_LENGTH = 40
    MAX_LENGTH = 12_000

    def __init__(self, database: Database):
        self.database = database
        self._seed()

    def _seed(self) -> None:
        if self.database.scalar("SELECT COUNT(*) FROM main_prompt_versions"):
            return
        now = utc_now()
        prompt_hash = sha256_text(DEFAULT_MAIN_PROMPT)
        with self.database.transaction() as connection:
            connection.execute(
                """
                INSERT INTO main_prompt_versions(
                    id, version_no, content, lifecycle, created_by, rationale,
                    source_ref, created_session_id, created_at, activated_at
                ) VALUES (?, 1, ?, 'active', 'systems_engineer', ?, ?, NULL, ?, ?)
                """,
                (
                    stable_id("main-prompt", prompt_hash),
                    DEFAULT_MAIN_PROMPT,
                    "Synthetic public demonstration default.",
                    "synthetic:public-demo",
                    now,
                    now,
                ),
            )

    def active(self) -> dict[str, Any]:
        with self.database.connect() as connection:
            return self._active_in_transaction(connection)

    def _active_in_transaction(self, connection: Any) -> dict[str, Any]:
        """Read the active prompt inside a caller-owned transaction."""

        row = connection.execute(
            """
            SELECT * FROM main_prompt_versions
            WHERE lifecycle = 'active'
            ORDER BY version_no DESC
            LIMIT 1
            """
        ).fetchone()
        if row is None:
            raise RuntimeError("No active main prompt exists.")
        return self._serialize(row)

    def update(
        self,
        content: str,
        *,
        created_by: str,
        rationale: str,
        source_ref: str,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        with self.database.transaction() as connection:
            return self._update_in_transaction(
                connection,
                content,
                created_by=created_by,
                rationale=rationale,
                source_ref=source_ref,
                session_id=session_id,
            )

    def _update_in_transaction(
        self,
        connection: Any,
        content: str,
        *,
        created_by: str,
        rationale: str,
        source_ref: str,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Create and activate a prompt version in a caller-owned transaction."""

        normalized = content.strip()
        if not self.MIN_LENGTH <= len(normalized) <= self.MAX_LENGTH:
            raise ValueError(
                f"Main prompt must be {self.MIN_LENGTH}-{self.MAX_LENGTH} characters."
            )
        active = self._active_in_transaction(connection)
        if normalized == active["content"]:
            return {**active, "unchanged": True}
        now = utc_now()
        version_no = int(active["version"]) + 1
        prompt_id = stable_id(
            "main-prompt",
            str(version_no),
            sha256_text(normalized),
        )
        connection.execute(
            """
            UPDATE main_prompt_versions
            SET lifecycle = 'superseded'
            WHERE lifecycle = 'active'
            """
        )
        connection.execute(
            """
            INSERT INTO main_prompt_versions(
                id, version_no, content, lifecycle, created_by, rationale,
                source_ref, created_session_id, created_at, activated_at
            ) VALUES (?, ?, ?, 'active', ?, ?, ?, ?, ?, ?)
            """,
            (
                prompt_id,
                version_no,
                normalized,
                created_by,
                rationale.strip() or "Main prompt update.",
                source_ref,
                session_id,
                now,
                now,
            ),
        )
        return self._active_in_transaction(connection)

    def list(self) -> list[dict[str, Any]]:
        with self.database.connect() as connection:
            rows = connection.execute(
                """
                SELECT * FROM main_prompt_versions
                ORDER BY version_no DESC
                """
            ).fetchall()
        return [self._serialize(row) for row in rows]

    def reactivate(
        self,
        prompt_id: str,
        *,
        rationale: str,
    ) -> dict[str, Any]:
        """Restore a prior prompt version for an explicit rollback."""

        with self.database.transaction() as connection:
            return self._reactivate_in_transaction(
                connection,
                prompt_id,
                rationale=rationale,
            )

    def _reactivate_in_transaction(
        self,
        connection: Any,
        prompt_id: str,
        *,
        rationale: str,
    ) -> dict[str, Any]:
        """Reactivate a prompt version inside a caller-owned transaction."""

        now = utc_now()
        target = connection.execute(
            "SELECT id FROM main_prompt_versions WHERE id = ?",
            (prompt_id,),
        ).fetchone()
        if target is None:
            raise KeyError(prompt_id)
        connection.execute(
            """
            UPDATE main_prompt_versions
            SET lifecycle = 'superseded'
            WHERE lifecycle = 'active'
            """
        )
        connection.execute(
            """
            UPDATE main_prompt_versions
            SET lifecycle = 'active', rationale = ?, activated_at = ?
            WHERE id = ?
            """,
            (rationale.strip() or "Rolled back by Maya Meditation.", now, prompt_id),
        )
        return self._active_in_transaction(connection)

    @staticmethod
    def _serialize(row: Any) -> dict[str, Any]:
        return {
            "id": row["id"],
            "version": row["version_no"],
            "content": row["content"],
            "lifecycle": row["lifecycle"],
            "createdBy": row["created_by"],
            "rationale": row["rationale"],
            "sourceRef": row["source_ref"],
            "createdSessionId": row["created_session_id"],
            "createdAt": row["created_at"],
            "activatedAt": row["activated_at"],
        }
