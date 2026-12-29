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
def serve(responses, *, omit_304_etag=False):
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
                if not omit_304_etag:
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


def expire(body, tag):
    info = Path(str(body) + ".info.json")
    stale = dict(json.loads(info.read_bytes()), checked_at=0)
    assert stale["etag"] == tag
    info.write_text(json.dumps(stale))
    return info, stale


def interrupted(original, replacement, cache):
    # A partial gzip stream cannot decode if it survives into the 304 attempt.
    responses = [(original, A, False), (gzip.compress(replacement), B, True), (original, A, False)]
    with serve(responses) as (url, requests):
        assert load(url, cache)
        body = Catalog.cache_file(url, cache_dir=cache)
        before = version(body)
        info, stale = expire(body, A)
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
    responses = [(original, A, False), (replacement, tag, False)]
    if tag:
        responses.append((replacement, tag, False))  # 304 without an ETag
    responses.append((original, A, False))
    with serve(responses, omit_304_etag=bool(tag)) as (url, requests):
        assert load(url, cache)
        body = Catalog.cache_file(url, cache_dir=cache)
        assert not load(url, cache, refresh=True)
        assert requests == [None, A] and body.read_bytes() == replacement
        if tag:
            # A 200 replaces the validator. A 304 without an ETag must keep it.
            before = version(body)
            info, _ = expire(body, tag)
            assert not load(url, cache)
            assert requests == [None, A, tag]
            assert version(body) == before and body.read_bytes() == replacement
            updated = json.loads(info.read_bytes())
            assert updated["checked_at"] > 0 and updated["etag"] == tag
            assert not load(url, cache) and len(requests) == 3
        restored = load(url, cache, refresh=True)
        if tag:
            assert restored and requests == [None, A, tag, tag]
        else:
            assert requests == [None, A, None if restored else A]
        assert load(url, cache) == restored and len(requests) == len(responses)
        assert body.read_bytes() == (original if restored else replacement)
        return restored, requests[-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path, help="vc_reader/tests/fixtures/training/catalog.json")
    parser.add_argument("--strict", action="store_true", help="fail if B stays cached after A returns")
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
        for case, tag in (("Tagged", B), ("Untagged", None)):
            restored, sent = replacement_cycle(original, replacement, tag, root / case.lower())
            outcome = "restored A" if restored else "stale B after 304"
            print(f"{case} replacement: {outcome} (last If-None-Match: {sent or 'absent'})")
            if args.strict and not restored:
                raise SystemExit("The cached catalog still lacks segment " + SEGMENT)


if __name__ == "__main__":
    main()
