"""A different redirect destination cannot confirm the previous file's tag."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
from vc_reader import Catalog


# A transient 5xx can be retried and succeed before the cache sees a failure.
@pytest.mark.parametrize("retry_status", [200, 304, 404, 410])
def test_redirect_recovery(tmp_path, retry_status):
    full = (Path(__file__).parent / "fixtures/training/catalog.json").read_bytes()
    sample, segment = "PHerc0009B", "20250919125754"
    data = json.loads(full)
    del data["samples"][sample]["segments"][segment]
    old = json.dumps(data).encode()
    target = "/old?key=first"
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path == "/current":
                self.send_response(302)
                self.send_header("Location", target)
                self.end_headers()
                return
            if self.path != target:
                self.send_error(404)
                return
            tag = self.headers.get("If-None-Match")
            requests.append((self.path, tag))
            response = 304 if tag == '"1"' else 200
            if len(requests) == 3:
                response = retry_status
            self.send_response(response)
            self.send_header("ETag", '"error"' if response >= 400 else '"1"')
            body = (old if self.path.startswith("/old") else full) if response == 200 else b""
            if response != 304:
                self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if body:
                self.wfile.write(body)

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02})
        worker.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}/current"

            def present(refresh=False):
                catalog = Catalog.load(url, cache_dir=tmp_path, timeout=5, refresh=refresh)
                return segment in catalog.raw["samples"][sample]["segments"]

            assert not present()
            assert requests == [(target, None)]
            path = Catalog.cache_file(url, cache_dir=tmp_path)
            info = Path(str(path) + ".info.json")
            stale = dict(json.loads(info.read_bytes()), checked_at=0)
            info.write_text(json.dumps(stale))
            before = info.read_bytes()
            assert b"key=first" not in before
            target = "/new?key=second"

            if retry_status != 200:
                with pytest.warns(UserWarning) as caught:
                    assert not present()
                assert len(caught) == 1
                assert requests[1:] == [(target, '"1"'), (target, None)]
                assert info.read_bytes() == before and path.read_bytes() == old
            n = len(requests)
            assert present()
            assert requests[n:] == [(target, '"1"'), (target, None)]
            assert path.read_bytes() == full and b"key=second" not in info.read_bytes()
            assert json.loads(info.read_bytes())["checked_at"] > 0
            n = len(requests)
            assert present() and len(requests) == n
            assert present(refresh=True) and requests[n:] == [(target, '"1"')]
        finally:
            server.shutdown()
            worker.join()
