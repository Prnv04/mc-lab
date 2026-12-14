"""``python -m mclab.api [--port 8000]``: run the API with uvicorn (replay mode unless MCLAB_MODE=live)."""

import argparse

import uvicorn

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    uvicorn.run("mclab.api.app:app", host=a.host, port=a.port)
