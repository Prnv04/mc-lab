"""``python -m mclab.api [--port 8000]``: run the API with uvicorn (replay mode unless MCLAB_MODE=live)."""

import argparse
import ipaddress
import os

import uvicorn

from mclab.api import auth


def is_loopback(host: str) -> bool:
    try:
        return host == "localhost" or ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    if not is_loopback(a.host) and not auth.enabled():
        raise SystemExit("refusing to listen beyond this computer without logins: set MCLAB_AUTH=on")
    # FORWARDED_ALLOW_IPS: the reverse proxy whose client address and https headers are trusted
    uvicorn.run("mclab.api.app:app", host=a.host, port=a.port, proxy_headers=True,
                forwarded_allow_ips=os.environ.get("FORWARDED_ALLOW_IPS", "127.0.0.1"))
