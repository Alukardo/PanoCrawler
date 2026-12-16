"""Serve visualization assets and the configured metadata file read-only."""

from __future__ import annotations

from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def serve(project_root: Path, metadata_path: Path, *, port: int = 8765) -> None:
    class Handler(SimpleHTTPRequestHandler):
        def do_GET(self):
            if self.path.split("?", 1)[0] == "/data/info.csv":
                try:
                    payload = metadata_path.read_bytes()
                except OSError:
                    self.send_error(404, "configured metadata file is unavailable")
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/csv; charset=utf-8")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return
            super().do_GET()

    handler = partial(Handler, directory=str(project_root))
    server = ThreadingHTTPServer(("127.0.0.1", port), handler)
    print(f"Visualization: http://127.0.0.1:{port}/web/visualization/")
    print(f"Metadata: {metadata_path}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
