from __future__ import annotations

from maya.runtime import Runtime
from maya.util import utc_now


def test_maintenance_usage_summarizes_current_run_and_lifetime(
    runtime: Runtime,
) -> None:
    now = utc_now()
    with runtime.database.transaction() as connection:
        connection.executemany(
            """
            INSERT INTO background_runs(
                id, kind, slot_key, status, scheduled_for,
                input_snapshot_hash, input_json, result_json, error,
                attempt_no, lease_expires_at, created_at, started_at,
                updated_at, completed_at
            ) VALUES (?, 'reflection', ?, 'completed', ?, NULL, '{}', '{}',
                      NULL, 1, NULL, ?, ?, ?, ?)
            """,
            [
                ("run-current", "slot-current", now, now, now, now, now),
                ("run-older", "slot-older", now, now, now, now, now),
            ],
        )
    runtime.maintenance_usage.record(
        {
            "backgroundRunId": "run-current",
            "operationId": "extract-1",
            "provider": "deepseek",
            "model": "deepseek-v4-flash",
            "purpose": "maya_meditation_claim_extraction",
            "requestId": "request-current",
            "rawUsage": {
                "prompt_tokens": 1500,
                "prompt_cache_hit_tokens": 500,
                "prompt_cache_miss_tokens": 1000,
                "completion_tokens": 200,
            },
        }
    )
    runtime.maintenance_usage.record(
        {
            "backgroundRunId": "run-older",
            "operationId": "linkage-1",
            "provider": "deepseek",
            "model": "deepseek-v4-flash",
            "purpose": "maya_meditation_global_linkage",
            "requestId": "request-older",
            "rawUsage": {
                "prompt_tokens": 100,
                "completion_tokens": 10,
            },
        }
    )

    summary = runtime.maintenance_usage.summary("run-current")

    assert summary["trackedRunId"] == "run-current"
    assert summary["currentRun"]["eventCount"] == 1
    assert summary["currentRun"]["costUsd"] == "0.00019740"
    assert summary["currentRun"]["inputTokens"] == 1000
    assert summary["currentRun"]["cachedInputTokens"] == 500
    assert summary["currentRun"]["outputTokens"] == 200
    assert summary["lifetime"]["eventCount"] == 2
    assert summary["lifetime"]["costUsd"] == "0.00021420"
    assert {
        purpose["purpose"] for purpose in summary["lifetime"]["purposes"]
    } == {
        "maya_meditation_claim_extraction",
        "maya_meditation_global_linkage",
    }
