from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from maya.db import Database
from maya.util import canonical_json, sha256_text, stable_id, utc_now

EDITABLE_ROOTS = {
    "version",
    "lifecycle",
    "facets",
    "sourceRefs",
    "changeRationale",
    "voiceProfileRef",
    "extensions",
}
SEMVER_PATTERN = re.compile(
    r"^(?P<major>\d+)\.(?P<minor>\d+)\.(?P<patch>\d+)"
    r"(?:-(?P<prerelease>[0-9A-Za-z.-]+))?$"
)


class IdentityError(ValueError):
    pass


class IdentityService:
    def __init__(self, database: Database, schema_path: Path):
        self.database = database
        self.schema_path = schema_path
        self.schema = json.loads(schema_path.read_text(encoding="utf-8"))
        self.validator = Draft202012Validator(self.schema)

    def validate(self, identity: dict[str, Any]) -> None:
        errors = sorted(self.validator.iter_errors(identity), key=lambda error: list(error.path))
        if errors:
            details = "; ".join(
                f"{'/'.join(map(str, error.path)) or '<root>'}: {error.message}"
                for error in errors
            )
            raise IdentityError(details)

    def load_seed(self, path: Path) -> dict[str, Any]:
        identity = json.loads(path.read_text(encoding="utf-8"))
        self.validate(identity)
        return identity

    def active(self) -> dict[str, Any]:
        with self.database.connect() as connection:
            return self._active_in_transaction(connection)

    def _active_in_transaction(self, connection: Any) -> dict[str, Any]:
        """Read the active identity inside a caller-owned transaction."""

        row = connection.execute(
            """
            SELECT id, version, content_json, content_hash, lifecycle, parent_hash,
                   rationale, created_at, activated_at
            FROM identity_snapshots
            WHERE lifecycle = 'active'
            """
        ).fetchone()
        if row is None:
            raise IdentityError("No active identity snapshot")
        return {
            "snapshotId": row["id"],
            "version": row["version"],
            "content": json.loads(row["content_json"]),
            "contentHash": row["content_hash"],
            "lifecycle": row["lifecycle"],
            "parentHash": row["parent_hash"],
            "rationale": row["rationale"],
            "createdAt": row["created_at"],
            "activatedAt": row["activated_at"],
        }

    def by_hash(self, content_hash: str) -> dict[str, Any] | None:
        with self.database.connect() as connection:
            row = connection.execute(
                "SELECT * FROM identity_snapshots WHERE content_hash = ?",
                (content_hash,),
            ).fetchone()
        if row is None:
            return None
        return dict(row)

    def apply_patch(
        self,
        identity: dict[str, Any],
        patch: list[dict[str, Any]],
    ) -> dict[str, Any]:
        result = copy.deepcopy(identity)
        for index, operation in enumerate(patch):
            op = operation.get("op")
            path = operation.get("path")
            if op not in {"add", "replace", "remove"} or not isinstance(path, str):
                raise IdentityError(f"Patch operation {index} is invalid")
            tokens = self._pointer_tokens(path)
            if not tokens or tokens[0] not in EDITABLE_ROOTS:
                raise IdentityError(f"Patch path is outside Maya-editable identity: {path}")
            parent, key = self._resolve_parent(result, tokens)
            if op == "remove":
                self._remove(parent, key, path)
            else:
                if "value" not in operation:
                    raise IdentityError(f"Patch operation {index} requires a value")
                self._set(parent, key, operation["value"], replace=op == "replace", path=path)
        self.validate(result)
        if self._compare_semver(result["version"], identity["version"]) <= 0:
            raise IdentityError(
                "Identity patches must increase /version from "
                f"{identity['version']} to a greater semantic version; "
                f"received {result['version']}"
            )
        return result

    def activate(
        self,
        identity: dict[str, Any],
        parent_hash: str,
        rationale: str,
    ) -> str:
        with self.database.transaction() as connection:
            return self._activate_in_transaction(
                connection,
                identity,
                parent_hash,
                rationale,
            )

    def _activate_in_transaction(
        self,
        connection: Any,
        identity: dict[str, Any],
        parent_hash: str,
        rationale: str,
    ) -> str:
        """Activate an identity snapshot inside a caller-owned transaction."""

        self.validate(identity)
        content_json = canonical_json(identity)
        content_hash = sha256_text(content_json)
        snapshot_id = stable_id("identity", content_hash)
        now = utc_now()
        connection.execute(
            """
            UPDATE identity_snapshots
            SET lifecycle = 'superseded'
            WHERE lifecycle = 'active'
            """
        )
        connection.execute(
            """
            INSERT INTO identity_snapshots(
                id, version, content_json, content_hash, lifecycle, parent_hash,
                rationale, created_at, activated_at
            ) VALUES (?, ?, ?, ?, 'active', ?, ?, ?, ?)
            """,
            (
                snapshot_id,
                identity["version"],
                content_json,
                content_hash,
                parent_hash,
                rationale,
                now,
                now,
            ),
        )
        return content_hash

    def reactivate(self, content_hash: str, rationale: str) -> None:
        with self.database.transaction() as connection:
            self._reactivate_in_transaction(
                connection,
                content_hash,
                rationale,
            )

    def _reactivate_in_transaction(
        self,
        connection: Any,
        content_hash: str,
        rationale: str,
    ) -> None:
        """Reactivate an identity snapshot inside a caller-owned transaction."""

        target = connection.execute(
            "SELECT id FROM identity_snapshots WHERE content_hash = ?",
            (content_hash,),
        ).fetchone()
        if target is None:
            raise IdentityError(f"Unknown identity hash: {content_hash}")
        connection.execute(
            """
            UPDATE identity_snapshots
            SET lifecycle = 'rolled_back'
            WHERE lifecycle = 'active'
            """,
        )
        connection.execute(
            """
            UPDATE identity_snapshots
            SET lifecycle = 'active', rationale = ?, activated_at = ?
            WHERE content_hash = ?
            """,
            (rationale, utc_now(), content_hash),
        )

    @staticmethod
    def _pointer_tokens(path: str) -> list[str]:
        if not path.startswith("/"):
            raise IdentityError(f"Invalid JSON pointer: {path}")
        if path == "/":
            return []
        return [part.replace("~1", "/").replace("~0", "~") for part in path[1:].split("/")]

    @staticmethod
    def _resolve_parent(document: Any, tokens: list[str]) -> tuple[Any, str]:
        current = document
        for token in tokens[:-1]:
            if isinstance(current, list):
                try:
                    current = current[int(token)]
                except (ValueError, IndexError) as error:
                    raise IdentityError(f"Invalid list path segment: {token}") from error
            elif isinstance(current, dict) and token in current:
                current = current[token]
            else:
                raise IdentityError(f"Unknown patch path segment: {token}")
        return current, tokens[-1]

    @staticmethod
    def _set(parent: Any, key: str, value: Any, *, replace: bool, path: str) -> None:
        if isinstance(parent, list):
            if key == "-" and not replace:
                parent.append(value)
                return
            try:
                index = int(key)
            except ValueError as error:
                raise IdentityError(f"Invalid list index in {path}") from error
            if replace:
                if index >= len(parent):
                    raise IdentityError(f"Cannot replace missing path: {path}")
                parent[index] = value
            else:
                if index > len(parent):
                    raise IdentityError(f"Cannot add outside list: {path}")
                parent.insert(index, value)
            return
        if not isinstance(parent, dict):
            raise IdentityError(f"Patch parent is not a container: {path}")
        if replace and key not in parent:
            raise IdentityError(f"Cannot replace missing path: {path}")
        parent[key] = value

    @staticmethod
    def _remove(parent: Any, key: str, path: str) -> None:
        if isinstance(parent, list):
            try:
                del parent[int(key)]
            except (ValueError, IndexError) as error:
                raise IdentityError(f"Cannot remove missing path: {path}") from error
            return
        if not isinstance(parent, dict) or key not in parent:
            raise IdentityError(f"Cannot remove missing path: {path}")
        del parent[key]

    @staticmethod
    def _compare_semver(candidate: str, current: str) -> int:
        candidate_match = SEMVER_PATTERN.fullmatch(candidate)
        current_match = SEMVER_PATTERN.fullmatch(current)
        if candidate_match is None or current_match is None:
            raise IdentityError(
                "Identity versions must use semantic versioning: major.minor.patch"
            )
        candidate_core = tuple(
            int(candidate_match.group(name)) for name in ("major", "minor", "patch")
        )
        current_core = tuple(
            int(current_match.group(name)) for name in ("major", "minor", "patch")
        )
        if candidate_core != current_core:
            return 1 if candidate_core > current_core else -1
        candidate_pre = candidate_match.group("prerelease")
        current_pre = current_match.group("prerelease")
        if candidate_pre == current_pre:
            return 0
        if candidate_pre is None:
            return 1
        if current_pre is None:
            return -1
        candidate_parts = candidate_pre.split(".")
        current_parts = current_pre.split(".")
        for candidate_part, current_part in zip(
            candidate_parts,
            current_parts,
            strict=False,
        ):
            if candidate_part == current_part:
                continue
            candidate_numeric = candidate_part.isdigit()
            current_numeric = current_part.isdigit()
            if candidate_numeric and current_numeric:
                return 1 if int(candidate_part) > int(current_part) else -1
            if candidate_numeric != current_numeric:
                return -1 if candidate_numeric else 1
            return 1 if candidate_part > current_part else -1
        return 1 if len(candidate_parts) > len(current_parts) else -1
