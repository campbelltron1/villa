"""Check the entire downloaded catalog before replacing a cached copy."""
import gzip
import io
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from vc_reader import Catalog


def compress(data):
    return gzip.compress(data, mtime=0)


def named_member(data, *, truncate=False):
    buf = io.BytesIO()
    with gzip.GzipFile(filename="catalog.json", fileobj=buf, mode="wb", mtime=0) as stream:
        stream.write(data)
    member = buf.getvalue()
    if truncate:
        # End inside FNAME, just before its required NUL terminator.
        return member[:member.index(b"catalog.json") + len(b"catalog.json")]
    return member


@pytest.mark.parametrize("encode, valid", [
    pytest.param(lambda b: b[:-10], False, id="invalid-json"),
    pytest.param(lambda b: compress(b)[:-1], False, id="short-footer"),
    pytest.param(lambda b: compress(b) + compress(b" ")[:-1], False, id="short-second-footer"),
    pytest.param(lambda b: compress(b) + named_member(b"", truncate=True), False, id="short-second-name"),
    pytest.param(lambda b: compress(b[:100]) + named_member(b[100:]), True, id="named-second-member"),
    pytest.param(lambda b: compress(b) + compress(b"{}"), False, id="two-json-documents"),
    pytest.param(lambda b: compress(b[:100]) + compress(b[100:]), True, id="split-json"),
    pytest.param(lambda b: compress(b) + b"\0" * 8, True, id="zero-padding"),
    pytest.param(compress, True, id="single-member"),
])
def test_catalog_refresh(tmp_path, encode, valid):
    original = (Path(__file__).parent / "fixtures/training/catalog.json").read_bytes()
    segment = "20250919125754"
    updated = original.replace(segment.encode(), b"20250919125755")
    assert updated != original
    responses = [(original, '"a"'), (encode(updated), '"b"'), (compress(updated), '"c"')]
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            body, etag = responses[len(requests)]
            requests.append(self.headers.get("If-None-Match"))
            self.send_response(200)
            self.send_header("ETag", etag)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        url = f"http://127.0.0.1:{server.server_port}/catalog.json"

        def segments():
            catalog = Catalog.load(url, cache_dir=tmp_path, timeout=5)
            return catalog.raw["samples"]["PHerc0009B"]["segments"]

        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02})
        thread.start()
        try:
            assert segment in segments()
            path = Catalog.cache_file(url, cache_dir=tmp_path)
            info = Path(str(path) + ".info.json")
            info.write_text(json.dumps(dict(json.loads(info.read_bytes()), checked_at=0)))
            stale = info.read_bytes()
            if not valid:
                with pytest.warns(UserWarning):
                    assert segment in segments()
                assert path.read_bytes() == original
                assert info.read_bytes() == stale

            assert segment not in segments()
            assert path.read_bytes() == updated
            fresh = json.loads(info.read_bytes())
            assert fresh["etag"] == ('"b"' if valid else '"c"')
            assert fresh["checked_at"] > 0
            assert segment not in segments()
            assert requests == ([None, '"a"'] if valid else [None, '"a"', '"a"'])
        finally:
            server.shutdown()
            thread.join()
