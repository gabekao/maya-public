from __future__ import annotations

import uvicorn

from .app import create_app
from .config import Settings


def main() -> None:
    settings = Settings.from_env()
    uvicorn.run(
        create_app(settings),
        host=settings.host,
        port=settings.port,
        proxy_headers=False,
        forwarded_allow_ips=None,
        server_header=False,
        ws_max_size=4 * 1024 * 1024,
    )


if __name__ == "__main__":
    main()
