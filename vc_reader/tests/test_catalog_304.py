"""A 304 can renew only the catalog named by the request."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from vc_reader import Catalog


@pytest.mark.parametrize("sent, returned, accepted", [
    (None, None, False),
    (None, '"a"', False),
    ('"b"', '"a"', False),
    ('"b"', None, True),
    ('"b"', '"b"', True),
    ('"b"', 'W/"b"', True),
    ('W/"b"', 'W/"b"', True),
    ('W/"b"', 'W/"a"', False),
    ('W/"b"', '"b"', False),
])
def test_catalog_304(tmp_path, sent, returned, accepted):
    check_304(tmp_path, sent, returned, accepted)


@pytest.mark.parametrize("field", ["checked_at", "etag", "body_sha256", "target_sha256"])
def test_malformed_sidecar_cannot_renew_catalog(tmp_path, field):
    # A usable body can still serve as a fallback, but the next GET must
    # repair the cache before it can be treated as fresh again.
    check_304(tmp_path, '"a"', None, accepted=False, malformed=field)


def check_304(tmp_path, tag, returned, accepted, *, malformed=None):
    original = (Path(__file__).parent / "fixtures/training/catalog.json").read_bytes()
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            requests.append(self.headers.get("If-None-Match"))
            if len(requests) == 2:
                self.send_response(304)
                if returned:
                    self.send_header("ETag", returned)
                self.end_headers()
                return
            self.send_response(200)
            if tag:
                self.send_header("ETag", tag)
            self.send_header("Content-Length", str(len(original)))
            self.end_headers()
            self.wfile.write(original)

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02})
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}/catalog.json"

            def load():
                Catalog.load(url, cache_dir=tmp_path, timeout=5)

            load()
            body = Catalog.cache_file(url, cache_dir=tmp_path)
            info = Path(str(body) + ".info.json")
            stale = dict(json.loads(info.read_bytes()), checked_at=0)
            if malformed:
                stale[malformed] = []
            sent = None if malformed else tag
            info.write_text(json.dumps(stale))
            if accepted:
                load()
                updated = json.loads(info.read_bytes())
                assert updated["checked_at"] > 0 and updated["etag"] == (returned or sent)
            else:
                with pytest.warns(UserWarning):
                    load()
                assert json.loads(info.read_bytes()) == stale
            assert requests == [None, sent] and body.read_bytes() == original
            load()
            load()
            assert requests == ([None, sent] if accepted else [None, sent, sent])
        finally:
            server.shutdown()
            thread.join()


def test_delayed_304_cannot_validate_a_replacement(tmp_path):
    original = (Path(__file__).parent / "fixtures/training/catalog.json").read_bytes()
    other = original.replace(b"20250919125754", b"20250919125755")
    assert other != original and len(other) == len(original)
    tag = '"original"'
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            requests.append(self.headers.get("If-None-Match"))
            if requests[-1] == tag:
                if len(requests) == 2:
                    # Replace the file after the client chose its validator, before
                    # the 304 can renew it. The response only confirms the old bytes.
                    replacement = tmp_path / "replacement.json"
                    replacement.write_bytes(other)
                    replacement.replace(body)
                self.send_response(304)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("ETag", tag)
            self.send_header("Content-Length", str(len(original)))
            self.end_headers()
            self.wfile.write(original)

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        url = f"http://127.0.0.1:{server.server_port}/catalog.json"
        body = Catalog.cache_file(url, cache_dir=tmp_path)
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02})
        thread.start()
        try:
            def refresh():
                return Catalog.load(url, cache_dir=tmp_path, refresh=True, timeout=5)

            refresh()
            refresh()
            assert requests == [None, tag] and body.read_bytes() == other
            restored = refresh()
            assert requests == [None, tag, None]
            assert body.read_bytes() == original
            assert "20250919125754" in restored.raw["samples"]["PHerc0009B"]["segments"]
        finally:
            server.shutdown()
            thread.join()
