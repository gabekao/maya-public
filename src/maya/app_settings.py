from __future__ import annotations

from typing import Any

from maya.config import Settings
from maya.db import Database


class AppSettingsService:
    """Mutable, non-secret runtime settings inside Maya's technical boundary."""

    def __init__(self, database: Database, defaults: Settings):
        self.database = database
        self.defaults = defaults
        self._defaults = {
            "context_input_budget_tokens": int(defaults.context_input_budget_tokens),
            "local_voice_default_preset": defaults.local_voice_default_preset,
            "transcript_default_days": int(defaults.transcript_default_days),
            "temporal_gate_enabled": bool(defaults.deepseek_temporal_gate_enabled),
            "temporal_gate_wake_threshold": float(
                defaults.temporal_gate_wake_threshold
            ),
            "temporal_followup_wake_seconds": int(
                defaults.temporal_followup_wake_seconds
            ),
        }
        with self.database.transaction() as connection:
            legacy_voice_preset = connection.execute(
                "SELECT value FROM app_meta WHERE key = 'evi_default_preset'"
            ).fetchone()
            if legacy_voice_preset is not None:
                connection.execute(
                    """
                    INSERT OR IGNORE INTO app_meta(key, value)
                    VALUES ('local_voice_default_preset', ?)
                    """,
                    (legacy_voice_preset["value"],),
                )
            for key, value in self._defaults.items():
                connection.execute(
                    """
                    INSERT OR IGNORE INTO app_meta(key, value)
                    VALUES (?, ?)
                    """,
                    (key, str(value)),
                )

    def get(self, key: str) -> bool | float | int | str:
        with self.database.connect() as connection:
            return self._get_in_transaction(connection, key)

    def _get_in_transaction(
        self,
        connection: Any,
        key: str,
    ) -> bool | float | int | str:
        """Read a mutable setting inside a caller-owned transaction."""

        if key not in self._defaults:
            raise KeyError(key)
        row = connection.execute(
            "SELECT value FROM app_meta WHERE key = ?",
            (key,),
        ).fetchone()
        value = row["value"] if row is not None else None
        if value is None:
            return self._defaults[key]
        if key in {"context_input_budget_tokens", "transcript_default_days"}:
            return int(value)
        if key == "temporal_followup_wake_seconds":
            return int(value)
        if key == "temporal_gate_wake_threshold":
            return float(value)
        if key == "temporal_gate_enabled":
            return str(value).strip().lower() in {"1", "true", "yes", "on"}
        return str(value)

    def all(self) -> dict[str, Any]:
        return {
            "contextInputBudgetTokens": self.get("context_input_budget_tokens"),
            "localVoiceDefaultPreset": self.get("local_voice_default_preset"),
            "transcriptDefaultDays": self.get("transcript_default_days"),
            "temporalGateEnabled": self.get("temporal_gate_enabled"),
            "temporalGateWakeThreshold": self.get(
                "temporal_gate_wake_threshold"
            ),
            "temporalFollowupWakeSeconds": self.get(
                "temporal_followup_wake_seconds"
            ),
        }

    def set(self, key: str, value: Any) -> dict[str, Any]:
        with self.database.transaction() as connection:
            return self._set_in_transaction(
                connection,
                key,
                value,
            )

    def _set_in_transaction(
        self,
        connection: Any,
        key: str,
        value: Any,
    ) -> dict[str, Any]:
        """Write a mutable setting inside a caller-owned transaction."""

        normalized = self.validate(key, value)
        connection.execute(
            """
            INSERT INTO app_meta(key, value)
            VALUES (?, ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value
            """,
            (key, str(normalized)),
        )
        return {"key": key, "value": normalized}

    def set_many(self, values: dict[str, Any]) -> dict[str, Any]:
        normalized = {
            key: self.validate(key, value)
            for key, value in values.items()
        }
        with self.database.transaction() as connection:
            connection.executemany(
                """
                INSERT INTO app_meta(key, value)
                VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                [(key, str(value)) for key, value in normalized.items()],
            )
        return normalized

    def validate(self, key: str, value: Any) -> bool | float | int | str:
        if key == "context_input_budget_tokens":
            if not isinstance(value, int) or not 8_000 <= value <= 900_000:
                raise ValueError(
                    "context_input_budget_tokens must be an integer from 8000 to 900000"
                )
            return value
        if key == "local_voice_default_preset":
            preset = str(value).strip().lower()
            if preset not in {"responsive", "balanced", "patient"}:
                raise ValueError(
                    "local_voice_default_preset must be responsive, balanced, or patient"
                )
            return preset
        if key == "transcript_default_days":
            if not isinstance(value, int) or value < -1:
                raise ValueError(
                    "transcript_default_days must be -1 or a non-negative integer"
                )
            return value
        if key == "temporal_gate_enabled":
            if not isinstance(value, bool):
                raise ValueError("temporal_gate_enabled must be a boolean")
            return value
        if key == "temporal_gate_wake_threshold":
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(
                    "temporal_gate_wake_threshold must be a number from 0.05 to 0.95"
                )
            normalized = float(value)
            if not 0.05 <= normalized <= 0.95:
                raise ValueError(
                    "temporal_gate_wake_threshold must be a number from 0.05 to 0.95"
                )
            return normalized
        if key == "temporal_followup_wake_seconds":
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or not 1 <= value <= 600
            ):
                raise ValueError(
                    "temporal_followup_wake_seconds must be an integer from 1 to 600"
                )
            return value
        raise KeyError(key)
