"""Replay conditional catalog requests against a loopback server."""
import argparse
import gzip
import json
import tempfile
import threading
import warnings
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from vc_reader import Catalog

SAMPLE = "PHerc0009B"
SEGMENT = "20250919125754"
A, B = '"catalog-a"', '"catalog-b"'


@contextmanager
def serve(responses):
    """Each GET consumes one (body, ETag, interrupt) tuple."""
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            tag = self.headers.get("If-None-Match")
            requests.append(tag)
            if self.path != "/catalog.json" or len(requests) > len(responses):
                self.send_error(404)
                return
            body, current, interrupt = responses[len(requests) - 1]
            if current and tag == current:
                self.send_response(304)
                self.send_header("ETag", current)
                self.end_headers()
                return
            self.send_response(200)
            if current:
                self.send_header("ETag", current)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body[:len(body) // 2] if interrupt else body)

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/catalog.json", requests
        finally:
            server.shutdown()
            thread.join()


def load(url, cache, **options):
    catalog = Catalog.load(url, cache_dir=cache, timeout=5, **options)
    return SEGMENT in catalog.raw["samples"][SAMPLE]["segments"]


def version(path):
    stat = path.stat()
    return stat.st_ino, stat.st_size, stat.st_mtime_ns


def interrupted(original, replacement, cache):
    # A partial gzip stream cannot decode if it survives into the 304 attempt.
    responses = [(original, A, False), (gzip.compress(replacement), B, True), (original, A, False)]
    with serve(responses) as (url, requests):
        assert load(url, cache)
        body = Catalog.cache_file(url, cache_dir=cache)
        before = version(body)
        info = Path(str(body) + ".info.json")
        stale = dict(json.loads(info.read_bytes()), checked_at=0)
        assert stale["etag"] == A
        info.write_text(json.dumps(stale))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            assert load(url, cache)
        retried = len(requests) == 3
        if retried:
            assert not caught, caught
        else:
            assert requests == [None, A] and len(caught) == 1
            assert issubclass(caught[0].category, UserWarning), caught
            assert json.loads(info.read_bytes()) == stale
            assert version(body) == before and body.read_bytes() == original
            assert load(url, cache)  # Explicit recovery after a stale fallback.
        updated = json.loads(info.read_bytes())
        assert updated["checked_at"] > 0 and updated["etag"] == A
        assert version(body) == before and body.read_bytes() == original
        assert load(url, cache) and requests == [None, A, A]
        return "automatic retry" if retried else "warning, explicit reload"


def replacement_cycle(original, replacement, tag, cache):
    # A -> B -> A. Only the tag for the body on disk can justify a 304.
    responses = [(original, A, False), (replacement, tag, False), (original, A, False)]
    with serve(responses) as (url, requests):
        assert load(url, cache)
        body = Catalog.cache_file(url, cache_dir=cache)
        assert not load(url, cache, refresh=True)
        assert body.read_bytes() == replacement
        restored = load(url, cache, refresh=True)
        assert requests == [None, A, tag if restored else A]
        assert load(url, cache) == restored and len(requests) == 3
        assert body.read_bytes() == (original if restored else replacement)
        if tag:
            assert restored
        outcome = "restored A" if restored else "stale B after 304"
        return f"{outcome} (last If-None-Match: {requests[-1] or 'absent'})"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path, help="vc_reader/tests/fixtures/training/catalog.json")
    args = parser.parse_args()
    if not __debug__:
        parser.error("run without -O so the checks execute")
    original = args.fixture.read_bytes()
    data = json.loads(original)
    del data["samples"][SAMPLE]["segments"][SEGMENT]
    replacement = json.dumps(data).encode()
    with tempfile.TemporaryDirectory() as directory, warnings.catch_warnings():
        warnings.simplefilter("error")
        root = Path(directory)
        print("Partial 200, then 304:", interrupted(original, replacement, root / "partial"))
        print("Tagged replacement:", replacement_cycle(original, replacement, B, root / "tagged"))
        print("Untagged replacement:", replacement_cycle(original, replacement, None, root / "untagged"))


if __name__ == "__main__":
    main()
