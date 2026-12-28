"""Audit exactly the Git index proposed for publication. Does not use private inputs."""
from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_PARTS = {
    ".codex", ".playwright-mcp", ".maya-runtime", ".maya-artifacts",
    "node_modules", ".venv", "models", "recordings", "captures", "exports",
    "private", "experiments", "directives", "__pycache__",
}
FORBIDDEN_SUFFIXES = {
    ".db", ".sqlite", ".sqlite3", ".jsonl", ".wav", ".mp3", ".mp4",
    ".flac", ".ogg", ".pkf", ".pem", ".key", ".pfx", ".zip", ".pyc",
    ".png", ".jpg", ".jpeg", ".gif", ".webp",
}
# Reviewed README images. Every other image or binary stays forbidden.
SCREENSHOT_DIR = "docs/screenshots"
SCREENSHOT_SIGNATURES = {
    ".png": (b"\x89PNG\r\n\x1a\n",),
    ".gif": (b"GIF87a", b"GIF89a"),
}
FORBIDDEN_NAMES = {"memory logs.json", "identity schema.json", "behavioral exemplars.json"}
SECRET_PATTERNS = {
    "private key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    "provider token": re.compile(r"\b(?:sk-[A-Za-z0-9_-]{24,}|gh[pousr]_[A-Za-z0-9]{30,})\b"),
    "cloud access key": re.compile(r"\bAKIA[A-Z0-9]{16}\b"),
    "personal filesystem path": re.compile(r"(?i)(?:[A-Z]:[\\/]+Users[\\/]+|/ho" r"me/)[^\s\"']+"),
    "tailnet address": re.compile(r"\b[\w-]+\.tail[a-z0-9]+\.ts\.net\b"),
}


def git(root: Path, *args: str) -> bytes:
    return subprocess.check_output(["git", "-C", str(root), *args])


def audit(root: Path = ROOT, *, revision: str | None = None,
          history: bool = False, emit: bool = True) -> list[str]:
    """Inspect stored Git blobs, never substitute working files for a commit/index."""
    errors: list[str] = []
    entries: list[tuple[str, str, str]] = []
    revisions = git(root, "rev-list", "--all").decode().splitlines() if history else []
    if revision:
        revisions = [git(root, "rev-parse", "--verify", revision + "^{commit}").decode().strip()]
    if history and not revisions:
        errors.append("No committed history to inspect.")
    for commit in revisions:
        metadata = git(root, "cat-file", "commit", commit).decode()
        for label, pattern in SECRET_PATTERNS.items():
            if pattern.search(metadata):
                errors.append(f"commit {commit[:12]}: {label} match (value omitted)")
        for item in filter(None, git(root, "ls-tree", "-r", "-z", commit).decode().split("\0")):
            attributes, name = item.split("\t", 1)
            mode, kind, blob = attributes.split()
            entries.append((mode if kind == "blob" else kind, blob, name))
    if not history and not revision:
        for item in filter(None, git(root, "ls-files", "--stage", "-z").decode().split("\0")):
            attributes, name = item.split("\t", 1)
            mode, blob, stage = attributes.split()
            entries.append((mode if stage == "0" else "conflict", blob, name))
    seen: set[tuple[str, str, str]] = set()
    for mode, blob, name in entries:
        if (mode, blob, name) in seen:
            continue
        seen.add((mode, blob, name))
        path = PurePosixPath(name)
        normalized_parts = {part.casefold() for part in path.parts}
        normalized_name = path.name.casefold()
        if mode not in {"100644", "100755"}:
            errors.append(f"{name}: symlink, submodule, or conflicted entry")
            continue
        raw = git(root, "cat-file", "blob", blob)
        screenshot = str(path.parent) == SCREENSHOT_DIR and raw.startswith(
            SCREENSHOT_SIGNATURES.get(path.suffix, ())
        )
        if (normalized_parts & FORBIDDEN_PARTS
                or path.suffix.lower() in FORBIDDEN_SUFFIXES and not screenshot
                or normalized_name in FORBIDDEN_NAMES or ".local." in normalized_name
                or re.search(r"\.(?:db|sqlite3?)(?:-|\.)", path.name, re.I)
                or normalized_name.startswith(".env") and normalized_name != ".env.example"):
            errors.append(f"{name}: forbidden private/generated artifact")
        try:
            # Image bytes become separators, so embedded text still meets the secret patterns.
            text = raw.decode("ascii", "replace") if screenshot else raw.decode("utf-8")
        except UnicodeDecodeError:
            errors.append(f"{name}: unreviewed binary")
            continue
        if "\0" in text and not screenshot:
            errors.append(f"{name}: binary content in a text file")
        for label, pattern in SECRET_PATTERNS.items():
            if pattern.search(text):
                errors.append(f"{name}: {label} match (value omitted)")
        if normalized_name == ".env.example":
            for line in text.splitlines():
                match = re.match(
                    r"\s*(?:export\s+)?(?P<quote>'?)(?P<key>[A-Z_][A-Z0-9_]*)"
                    r"(?P=quote)\s*=\s*(?P<value>.*?)\s*$",
                    line,
                    re.I,
                )
                if not match or not re.search(
                    r"(?:KEY|TOKEN|SECRET|PASSWORD)$", match["key"], re.I
                ):
                    continue
                value = match["value"]
                # Only unambiguously empty dotenv values are allowed. Reject
                # interpolation, escaped content, malformed or multiline quotes.
                empty = not value or value.startswith("#") or re.fullmatch(
                    r"(?:\"\"|'')\s*(?:#.*)?", value
                )
                if not empty:
                    errors.append(f"{name}: credential example must be empty (value omitted)")
        if name == "data/identity.genesis.json":
            seed = json.loads(text)
            if seed.get("facets") != [] or seed.get("sourceRefs") != ["synthetic:public-demo"]:
                errors.append(f"{name}: expected empty synthetic identity")
        if (name == "data/voice-profile.json"
                and json.loads(text).get("providerBinding") is not None):
            errors.append(f"{name}: demo must not include a personal provider binding")
    if not entries:
        errors.append("No files to inspect; stage files or select a populated revision.")
    if emit:
        print(json.dumps({"scope": "history" if history else revision or "index",
                          "fileVersions": len(seen), "findings": errors}, indent=2))
    return errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--revision", help="Audit an exact committed revision instead of the index")
    target.add_argument("--history", action="store_true", help="Audit every reachable commit")
    arguments = parser.parse_args()
    raise SystemExit(bool(audit(revision=arguments.revision, history=arguments.history)))
