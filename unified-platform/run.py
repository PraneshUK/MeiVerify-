"""Single-command launcher for DocAuth Unified Forensic & AI Studio."""

from __future__ import annotations

import os
import socket
import sys
from pathlib import Path

import uvicorn

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _detect_lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            if ip and not ip.startswith("127."):
                return ip
    except Exception:
        pass
    return "127.0.0.1"


def main() -> None:
    host = os.getenv("DOCAUTH_HOST", "0.0.0.0")
    port = int(os.getenv("DOCAUTH_PORT") or os.getenv("PORT") or "8050")
    lan_ip = _detect_lan_ip()
    print(f"Starting MeiVerify (Local:  http://127.0.0.1:{port})")
    if host == "0.0.0.0" and lan_ip != "127.0.0.1":
        print(f"Mobile / LAN access:           http://{lan_ip}:{port}")
    uvicorn.run("backend.main:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    main()
