"""Static server for web/ that sends the same security headers as vercel.json.

Usage (from web/):  python3 scripts/serve.py [port]     -> http://127.0.0.1:8000
Camera access needs a secure context; http://localhost and http://127.0.0.1 count as one.
"""

import functools
import http.server
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HEADERS = json.loads((ROOT / "vercel.json").read_text())["headers"][0]["headers"]


class Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, ".mjs": "text/javascript"}

    def end_headers(self):
        for h in HEADERS:
            self.send_header(h["key"], h["value"])
        super().end_headers()


def main() -> None:
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), functools.partial(Handler, directory=str(ROOT)))
    print(f"Serving {ROOT} on http://127.0.0.1:{port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
