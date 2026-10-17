from __future__ import annotations

import argparse
import asyncio
import json
import os
from contextlib import suppress
from pathlib import Path

import uvicorn

from maya.config import get_settings
from maya.runtime import Runtime


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="maya")
    subcommands = parser.add_subparsers(dest="command", required=True)
    subcommands.add_parser("init", help="Initialize local state and import the Genesis seed.")
    subcommands.add_parser("status", help="Print local runtime status.")
    subcommands.add_parser("import-legacy", help="Idempotently import memory logs.json.")
    history = subcommands.add_parser("import-history", help="Import a historical source.")
    history.add_argument("path", type=Path)
    dataset = subcommands.add_parser("export-dataset", help="Export a dataset release.")
    dataset.add_argument("version")
    serve = subcommands.add_parser("serve", help="Run the local API and built web UI.")
    serve.add_argument(
        "--host",
        choices=("127.0.0.1", "0.0.0.0"),
        help=(
            "Dashboard bind address. Defaults to MAYA_PUBLIC_DASHBOARD_HOST "
            "(127.0.0.1; the launcher can add tailnet-only HTTPS)."
        ),
    )
    serve.add_argument("--port", type=int, default=8180)
    serve.add_argument(
        "--stop-file",
        type=Path,
        help=argparse.SUPPRESS,
    )
    serve.add_argument(
        "--capture-provider-traffic",
        action="store_true",
        help=(
            "Capture sensitive provider and local-voice diagnostics until "
            "manually deleted."
        ),
    )
    return parser


async def serve(
    host: str,
    port: int,
    stop_file: Path | None = None,
    application: str = "maya.api:app",
) -> None:
    if host not in {"127.0.0.1", "0.0.0.0"}:
        raise ValueError(
            "Maya's dashboard host must be 127.0.0.1 or 0.0.0.0"
        )
    servers = [
        uvicorn.Server(
            uvicorn.Config(
                application,
                host=host,
                port=port,
                reload=False,
            )
        )
    ]
    watcher: asyncio.Task[None] | None = None

    if stop_file is not None:
        stop_file.unlink(missing_ok=True)

        async def watch_for_stop() -> None:
            while not all(server.should_exit for server in servers):
                if stop_file.exists():
                    for server in servers:
                        server.should_exit = True
                    return
                await asyncio.sleep(0.25)

        watcher = asyncio.create_task(watch_for_stop())

    try:
        await asyncio.gather(*(server.serve() for server in servers))
    finally:
        for server in servers:
            server.should_exit = True
        if watcher is not None:
            watcher.cancel()
            with suppress(asyncio.CancelledError):
                await watcher
        if stop_file is not None:
            stop_file.unlink(missing_ok=True)
def main() -> None:
    args = build_parser().parse_args()
    if args.command == "serve" and args.host:
        os.environ["MAYA_PUBLIC_DASHBOARD_HOST"] = args.host
        get_settings.cache_clear()
    if (
        args.command == "serve"
        and bool(getattr(args, "capture_provider_traffic", False))
    ):
        os.environ["MAYA_PUBLIC_PROVIDER_CAPTURE_ENABLED"] = "true"
        get_settings.cache_clear()
    settings = get_settings()
    if args.command == "serve":
        asyncio.run(
            serve(
                args.host or settings.dashboard_host,
                args.port,
                args.stop_file,
            )
        )
        return
    runtime = Runtime.create(settings)
    if args.command == "init":
        output = {
            "database": str(runtime.database.path),
            "identity": runtime.identity.active(),
            "legacyImport": runtime.legacy_import,
        }
    elif args.command == "status":
        output = {
            "database": str(runtime.database.path),
            "identity": runtime.identity.active(),
            "activeMemories": len(runtime.memories.list("active")),
            "historicalSources": len(runtime.history.list()),
            "brainConfigured": bool(runtime.brain.configured),
        }
    elif args.command == "import-legacy":
        if not settings.legacy_memory_path.exists():
            raise SystemExit(f"Missing {settings.legacy_memory_path}")
        output = runtime.memories.import_legacy(settings.legacy_memory_path)
    elif args.command == "import-history":
        path: Path = args.path
        output = runtime.history.import_bytes(
            file_name=path.name,
            content=path.read_bytes(),
            title=path.stem,
        )
    elif args.command == "export-dataset":
        output = runtime.datasets.export(args.version)
    else:
        raise SystemExit(f"Unknown command: {args.command}")
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
