"""Model downloads must never select credentials from the private installation."""

import ast
import os
import re
import sys
import types
from pathlib import Path

import pytest

from maya.db import Database
from maya.embeddings import EmbeddingService

ROOT = Path(__file__).resolve().parents[1]


def test_embedding_downloads_are_anonymous(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_TOKEN", "private-ambient-token")
    monkeypatch.setenv("HF_TOKEN_PATH", str(tmp_path / "private-token-file"))
    captured = []

    def download(**kwargs):
        captured.append(kwargs)
        raise RuntimeError("Mock cache miss or download stop; no network")

    hub = types.ModuleType("huggingface_hub")
    hub.snapshot_download = download
    embed = types.ModuleType("fastembed")
    embed.TextEmbedding = object
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setitem(sys.modules, "fastembed", embed)
    service = EmbeddingService(Database(tmp_path / "unused.db"), state_dir=tmp_path)
    assert service._load_model() is None
    assert [call["local_files_only"] for call in captured] == [True, False]
    assert all(call["token"] is False for call in captured)


@pytest.mark.parametrize("public_token", [None, "", "explicit-public-token"])
@pytest.mark.parametrize(
    "script,gated_calls",
    [
        ("provision_wsl.sh", [False, True]),
        ("provision_remote_gemma_wsl.sh", [True]),
        ("provision_remote_faster_whisper_wsl.sh", [False]),
    ],
)
def test_shell_download_calls_select_only_explicit_public_auth(
    monkeypatch, script, gated_calls, public_token
):
    monkeypatch.setenv("HF_TOKEN", "private-ambient-token")
    monkeypatch.setenv("HF_TOKEN_PATH", "/private/saved-token")
    if public_token is None:
        monkeypatch.delenv("MAYA_PUBLIC_HF_TOKEN", raising=False)
    else:
        monkeypatch.setenv("MAYA_PUBLIC_HF_TOKEN", public_token)
    source = (ROOT / "voice_sidecar" / "scripts" / script).read_text()
    calls = []
    for block in re.findall(r"<<'PY'\n(.*?)\nPY", source, re.DOTALL):
        calls.extend(
            node for node in ast.walk(ast.parse(block))
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "snapshot_download"
        )
    assert len(calls) == len(gated_calls)
    for call, gated in zip(calls, gated_calls, strict=True):
        # Evaluate the actual call's token expression through a mock downloader.
        # Other arguments and model checks are deliberately left unexecuted.
        token = next(keyword for keyword in call.keywords if keyword.arg == "token")
        probe = ast.Expression(ast.Call(
            func=ast.Name(id="snapshot_download", ctx=ast.Load()),
            args=[], keywords=[token],
        ))
        captured = {}
        eval(compile(ast.fix_missing_locations(probe), script, "eval"), {
            "os": os,
            "snapshot_download": lambda captured=captured, **kwargs: captured.update(kwargs),
        })
        assert captured["token"] == ((public_token or False) if gated else False)
