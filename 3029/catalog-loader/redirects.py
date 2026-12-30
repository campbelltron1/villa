"""Does a catalog refresh notice when a redirect selects a different file?"""
import argparse
import json
import tempfile
import threading
import warnings
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from revalidate import Catalog, SAMPLE, SEGMENT, load


SOURCE = "/current.json"
FIRST, SECOND = "/one.json", "/two.json"


def check(root, start, end, original, replacement, distinct):
    # Tags identify revisions within each file. Two files can both be at revision 1.
    files = {start: (replacement, '"1"')}
    if start != end:
        files[end] = (original, '"2"' if distinct else '"1"')
    target = start
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            tag = self.headers.get("If-None-Match")
            if self.path == SOURCE and target != SOURCE:
                requests.append((SOURCE, tag, 302))
                self.send_response(302)
                self.send_header("Location", target)
                self.end_headers()
                return
            if self.path != target:
                requests.append((self.path, tag, 404))
                self.send_error(404)
                return
            body, current = files[target]
            status = 304 if tag == current else 200
            requests.append((target, tag, status))
            self.send_response(status)
            self.send_header("ETag", current)
            if status == 200:
                self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if status == 200:
                self.wfile.write(body)

    def cold_requests():
        redirect = [] if target == SOURCE else [(SOURCE, None, 302)]
        return redirect + [(target, None, 200)]

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02})
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}{SOURCE}"
            cache = root / "warm"
            assert not load(url, cache)
            assert requests == cold_requests(), requests
            body = Catalog.cache_file(url, cache_dir=cache)
            assert body.read_bytes() == replacement

            target = end
            requests.clear()
            refreshed = load(url, cache, refresh=True)
            replies = [(tag, code) for path, tag, code in requests if path == end]
            assert replies and len(replies) <= 2, requests
            # A client may drop the conditional header when it follows a redirect.
            assert all(code != 404 and tag in (None, '"1"') for _, tag, code in requests), requests
            if end != SOURCE:
                assert 1 <= len(requests) - len(replies) <= len(replies), requests
            if len(replies) == 2:
                assert replies == [('"1"', 304), (None, 200)], requests
            if start == end == SOURCE:
                assert replies == [('"1"', 304)], requests
            assert body.read_bytes() == (original if refreshed else replacement)
            requests.clear()
            assert load(url, cache) == refreshed and not requests

            cold = load(url, root / "cold")
            assert requests == cold_requests(), requests
            assert cold == (start != end)
            if refreshed != cold:
                assert start != end and not distinct and replies == [('"1"', 304)], replies
            return " -> ".join(str(code) for _, code in replies), refreshed == cold
        finally:
            server.shutdown()
            thread.join()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--strict", action="store_true", help="fail if a refresh differs from a cold load")
    args = parser.parse_args()
    if not __debug__:
        parser.error("run without -O so the checks execute")
    original = args.fixture.read_bytes()
    data = json.loads(original)
    del data["samples"][SAMPLE]["segments"][SEGMENT]
    replacement = json.dumps(data).encode()
    cases = [
        ("Same direct file", SOURCE, SOURCE, False),
        ("Same redirect", FIRST, FIRST, False),
        ("New target, different tag", FIRST, SECOND, True),
        ("New target, same tag", FIRST, SECOND, False),
        ("Redirect added", SOURCE, SECOND, False),
        ("Redirect removed", FIRST, SOURCE, False),
    ]
    stale = []
    with tempfile.TemporaryDirectory() as directory, warnings.catch_warnings():
        warnings.simplefilter("error")
        for i, (name, start, end, distinct) in enumerate(cases):
            root = Path(directory) / str(i)
            replies, matches = check(root, start, end, original, replacement, distinct)
            print(f"{name}: {replies},", "matches cold load" if matches else f"missing {SEGMENT}")
            if not matches:
                stale.append(name)
    if args.strict and stale:
        raise SystemExit("Stale after refresh: " + ", ".join(stale))


if __name__ == "__main__":
    main()
