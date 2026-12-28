import runpy
import subprocess
from pathlib import Path

import pytest

AUDIT_PATH = Path(__file__).resolve().parents[1] / "scripts/audit_public_tree.py"
AUDIT = runpy.run_path(str(AUDIT_PATH))["audit"]


def git(root, *args):
    subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)


@pytest.fixture
def candidate(tmp_path):
    git(tmp_path, "init", "--template=")
    git(tmp_path, "config", "user.name", "Demo tests")
    git(tmp_path, "config", "user.email", "tests@example.invalid")
    git(tmp_path, "config", "commit.gpgsign", "false")
    return tmp_path


def test_audit_reads_index_and_rejects_nonempty_example_credential(candidate):
    example = candidate / ".env.example"
    example.write_text("DEMO_API_KEY=\n", encoding="utf-8")
    git(candidate, "add", ".")
    example.write_text("DEMO_API_KEY=synthetic-test-value\n", encoding="utf-8")
    assert AUDIT(candidate, emit=False) == []
    git(candidate, "add", ".")
    errors = AUDIT(candidate, emit=False)
    assert any("credential example must be empty" in error for error in errors)
    assert all("synthetic-test-value" not in error for error in errors)


def test_history_audit_catches_removed_file_not_present_in_head(candidate):
    forbidden = candidate / "recordings" / "sample.txt"
    forbidden.parent.mkdir()
    forbidden.write_text("Synthetic audit fixture.", encoding="utf-8")
    (candidate / "README.md").write_text("Synthetic test repository.", encoding="utf-8")
    git(candidate, "add", ".")
    git(candidate, "commit", "-m", "Fixture with excluded artifact")
    forbidden.unlink()
    git(candidate, "add", "--all")
    git(candidate, "commit", "-m", "Remove fixture")
    assert AUDIT(candidate, revision="HEAD", emit=False) == []
    history_errors = AUDIT(candidate, history=True, emit=False)
    assert any("recordings/sample.txt" in error for error in history_errors)


def test_audit_rejects_database_sidecars_and_binary_content(candidate):
    (candidate / "scratch.db-wal").write_bytes(b"synthetic binary" + bytes([0]))
    git(candidate, "add", ".")
    errors = AUDIT(candidate, emit=False)
    assert any("forbidden private/generated artifact" in error for error in errors)
    assert any("binary content" in error for error in errors)

    # Only real images inside docs/screenshots are allowed.
    (candidate / "scratch.db-wal").unlink()
    png = b"\x89PNG\r\n\x1a\n" + bytes([0, 255])
    screenshots = candidate / "docs" / "screenshots"
    screenshots.mkdir(parents=True)
    (screenshots / "demo.png").write_bytes(png)
    git(candidate, "add", "--all")
    assert AUDIT(candidate, emit=False) == []
    (screenshots / "fake.png").write_bytes(b"not an image" + bytes([0]))
    (candidate / "elsewhere.png").write_bytes(png)
    (screenshots / "leak.png").write_bytes(png + b"AKIA" + b"A" * 16)
    git(candidate, "add", "--all")
    errors = AUDIT(candidate, emit=False)
    assert not any("demo.png" in error for error in errors)
    for name in ("fake.png", "elsewhere.png", "leak.png"):
        assert any(name in error for error in errors)


@pytest.mark.parametrize("name", [
    ".ENV", "Private/note.txt", "RECORDINGS/note.txt",
    "Memory Logs.JSON", "settings.LOCAL.txt",
])
def test_audit_rejects_case_variants_of_private_artifacts(candidate, name):
    path = candidate / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("Synthetic audit fixture.", encoding="utf-8")
    git(candidate, "add", ".")
    errors = AUDIT(candidate, emit=False)
    assert any("forbidden private/generated artifact" in error for error in errors)


@pytest.mark.parametrize("assignment", [
    "export DEMO_API_KEY=synthetic-example",
    "export 'DEMO_API_KEY'=synthetic-example",
    "export demo_api_key='synthetic-example' # comment",
    'DEMO_API_KEY="synthetic-example" # comment',
    'DEMO_API_KEY=""synthetic-example',
    'DEMO_API_KEY="',
    'DEMO_API_KEY="${OTHER_KEY}"',
    "DEMO_API_KEY='#synthetic-example'",
])
def test_audit_rejects_nonempty_dotenv_forms(candidate, assignment):
    (candidate / ".ENV.EXAMPLE").write_text(assignment + "\n", encoding="utf-8")
    git(candidate, "add", ".")
    errors = AUDIT(candidate, emit=False)
    assert any("credential example must be empty" in error for error in errors)
    assert all("synthetic-example" not in error for error in errors)


@pytest.mark.parametrize("assignment", [
    "export DEMO_API_KEY=",
    "demo_api_key= # configure locally",
    'DEMO_API_KEY="" # configure locally',
    "DEMO_API_KEY='' # configure locally",
    "# DEMO_API_KEY=not-an-assignment",
])
def test_audit_accepts_empty_dotenv_forms(candidate, assignment):
    (candidate / ".env.example").write_text(assignment + "\n", encoding="utf-8")
    git(candidate, "add", ".")
    assert AUDIT(candidate, emit=False) == []
