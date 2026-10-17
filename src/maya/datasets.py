from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from maya.db import Database
from maya.util import canonical_json, new_id, sha256_bytes, stable_id, utc_now


class DatasetCompiler:
    def __init__(self, database: Database, export_dir: Path):
        self.database = database
        self.export_dir = export_dir

    def add_example(
        self,
        *,
        kind: str,
        messages: list[dict[str, str]],
        rejected_response: str | None,
        labels: list[str],
        source_refs: list[str],
        consent_scopes: list[str],
        identity_version: str,
        lifecycle: str = "active",
    ) -> str:
        if "behavioral_dataset" not in consent_scopes:
            raise ValueError("behavioral_dataset consent is required")
        if kind == "preference" and not rejected_response:
            raise ValueError("Preference examples require a rejected response")
        example_material = canonical_json(
            {
                "kind": kind,
                "messages": messages,
                "rejectedResponse": rejected_response,
                "sourceRefs": sorted(source_refs),
                "identityVersion": identity_version,
            }
        )
        example_id = stable_id("example", example_material)
        with self.database.transaction() as connection:
            connection.execute(
                """
                INSERT OR IGNORE INTO behavioral_examples(
                    id, kind, messages_json, rejected_response, labels_json,
                    source_refs_json, consent_scopes_json, identity_version,
                    lifecycle, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    example_id,
                    kind,
                    json.dumps(messages, ensure_ascii=False),
                    rejected_response,
                    json.dumps(labels),
                    json.dumps(source_refs),
                    json.dumps(consent_scopes),
                    identity_version,
                    lifecycle,
                    utc_now(),
                ),
            )
        return example_id

    def list_examples(self, lifecycle: str = "active") -> list[dict[str, Any]]:
        with self.database.connect() as connection:
            rows = connection.execute(
                """
                SELECT * FROM behavioral_examples
                WHERE lifecycle = ?
                ORDER BY created_at
                """,
                (lifecycle,),
            ).fetchall()
        return [
            {
                "exampleId": row["id"],
                "kind": row["kind"],
                "messages": json.loads(row["messages_json"]),
                "rejectedResponse": row["rejected_response"],
                "labels": json.loads(row["labels_json"]),
                "sourceRefs": json.loads(row["source_refs_json"]),
                "consentScopes": json.loads(row["consent_scopes_json"]),
                "identityVersion": row["identity_version"],
                "lifecycle": row["lifecycle"],
                "createdAt": row["created_at"],
            }
            for row in rows
        ]

    def export(self, version: str) -> dict[str, Any]:
        examples = self.list_examples("active")
        release_dir = self.export_dir / version
        release_dir.mkdir(parents=True, exist_ok=False)
        split_examples: dict[str, list[dict[str, Any]]] = {
            "train": [],
            "validation": [],
            "test": [],
        }
        seen_fingerprints: set[str] = set()
        for example in examples:
            if "behavioral_dataset" not in example["consentScopes"]:
                continue
            export_record = {
                "$schema": "https://maya.local/schemas/dataset-example.schema.json",
                "schemaVersion": "1.0.0",
                **{
                    key: value
                    for key, value in example.items()
                    if key
                    in {
                        "exampleId",
                        "kind",
                        "messages",
                        "rejectedResponse",
                        "labels",
                        "sourceRefs",
                        "consentScopes",
                        "identityVersion",
                    }
                },
            }
            fingerprint = sha256_bytes(canonical_json(export_record).encode("utf-8"))
            if fingerprint in seen_fingerprints:
                continue
            seen_fingerprints.add(fingerprint)
            source_group = sorted(export_record["sourceRefs"])[0]
            split_examples[self._split(source_group)].append(export_record)
        file_hashes: dict[str, str] = {}
        for split, records in split_examples.items():
            path = release_dir / f"{split}.jsonl"
            body = "".join(
                json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
                for record in records
            )
            path.write_text(body, encoding="utf-8")
            file_hashes[path.name] = sha256_bytes(body.encode("utf-8"))
        manifest = {
            "releaseId": new_id("dataset"),
            "version": version,
            "createdAt": utc_now(),
            "counts": {split: len(records) for split, records in split_examples.items()},
            "files": file_hashes,
            "splitPolicy": "sha256(primary source ref): train 0-79, validation 80-89, test 90-99",
            "sourceLevelSplit": True,
            "autobiographicalMemoriesIncludedByDefault": False,
        }
        manifest_path = release_dir / "manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        with self.database.transaction() as connection:
            connection.execute(
                """
                INSERT INTO dataset_releases(id, version, path, manifest_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    manifest["releaseId"],
                    version,
                    str(release_dir),
                    json.dumps(manifest),
                    manifest["createdAt"],
                ),
            )
        return manifest

    @staticmethod
    def _split(source_ref: str) -> str:
        bucket = int(sha256_bytes(source_ref.encode("utf-8"))[:8], 16) % 100
        if bucket < 80:
            return "train"
        if bucket < 90:
            return "validation"
        return "test"
