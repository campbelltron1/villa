"""Recreate the two catalog test inputs from pinned Villa commits."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
MAIN = "1ad413dc22b717e515e61c127a7864cf0bd17e91"
BASE = "f182f60bde294c50583515b7a1e97e44386af848"
CACHE = "b816f2e3baab2fcb8a0ddc93056ed27d989e80cf"
RENDER = "fa7d7cd65ae3e5c0d4504d7c3c5703a2b3dde0f3"
STORE_BASE = "54e1f07ad8097953035351f4b1db834ee1d59c99"
STORE = "f4347c3e7cb9b98a58fdf14346c2390cf30f056f"
PAIR = "94078911adb11eeceafb716b938ba7daeecdb832"
TRIO = "fbdff0416d3318ae2b0650a4021a5ce0f885ac03"
TESTS = ["test_native_catalog", "test_native_catalog_parse",
         "test_native_catalog_cache", "test_native_sources"]


def fetch(repo):
    # Two Git fetches, even for a large repository.
    repo.mkdir()
    git = ["git", "-C", repo]
    subprocess.check_call([*git, "init", "-q"])
    subprocess.check_call([*git, "remote", "add", "origin", "https://github.com/ScrollPrize/villa.git"])
    commits = [MAIN, BASE, CACHE, RENDER, STORE_BASE, STORE]
    subprocess.check_call([*git, "fetch", "--depth=1", "--filter=blob:none", "--no-tags",
                           "origin", *commits])
    blobs = set()
    for pin in commits:
        files = subprocess.check_output([*git, "ls-tree", "-rz", pin + ":vc_reader"])
        blobs.update(row.split(b"\t", 1)[0].split()[2] for row in files.split(b"\0")[:-1])
    subprocess.run([*git, "fetch", "--quiet", "--no-tags", "--no-write-fetch-head", "--stdin",
                    "origin"], input=b"\n".join(sorted(blobs)) + b"\n", check=True)


def prepare(repo, out):
    # Use a private index even in a sparse checkout. Only vc_reader is needed.
    def git(*args, data=None):
        return subprocess.check_output(
            ["git", "-C", repo, "-c", "core.sparseCheckout=false",
             "-c", "core.autocrlf=false", *args], input=data,
            env=dict(os.environ, GIT_INDEX_FILE=str(out / "index")))

    def apply(base, head, *options):
        patch = git("diff", "--no-ext-diff", "--no-textconv", "--binary",
                    "--src-prefix=a/", "--dst-prefix=b/", base + ":vc_reader", head + ":vc_reader")
        git("apply", "--cached", *options, "-", data=patch)

    def export(name, expected):
        tree = git("write-tree").decode().strip()
        if tree != expected:
            raise ValueError(f"{name} tree {tree}, expected {expected}")
        src = out / name / "vc_reader"
        src.mkdir(parents=True)
        git("checkout-index", "--all", "--prefix=" + str(src) + "/")
        # Detect any export filters that changed the bytes on disk.
        count = 0
        for entry in git("ls-tree", "-rz", tree).split(b"\0")[:-1]:
            meta, path = entry.split(b"\t", 1)
            file = src / os.fsdecode(path)
            data = file.read_bytes()
            blob = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
            if file.is_symlink() or meta != f"100644 blob {blob}".encode():
                raise ValueError(f"export mismatch at {file}")
            count += 1
        print(f"{name} {tree} ({count} files verified)", flush=True)

    out.mkdir()
    git("read-tree", MAIN + ":vc_reader")
    apply(MAIN, CACHE)
    # Keep the loader from #2955 when applying the rest of #3029.
    apply(BASE, RENDER, "--exclude=src/cpp/zarr/store_metadata.cpp")
    export("pair", PAIR)
    # Main already has the only declaration #3150 adds to catalog.hpp.
    apply(STORE_BASE, STORE, "--exclude=include/vc_reader/catalog.hpp")
    export("trio", TRIO)


def run(folder, probe):
    build = folder / "build"
    targets = TESTS + (["cache_probe"] if probe else [])
    subprocess.check_call(["cmake", "-S", HERE, "-B", build, "-G", "Unix Makefiles",
                           "-DREADER_DIR=" + str(folder / "vc_reader"),
                           "-DWITH_PROBE=" + ("ON" if probe else "OFF"),
                           "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_CXX_FLAGS_RELEASE=-O0 -DNDEBUG -g0"])
    subprocess.check_call(["cmake", "--build", build, "--parallel", "1", "--target", *targets])
    ctest = ["ctest", "--test-dir", build, "-R", "^(" + "|".join(TESTS) + ")$"]
    cases = json.loads(subprocess.check_output([*ctest, "--show-only=json-v1"]))["tests"]
    if sorted(case["name"] for case in cases) != sorted(TESTS):
        raise RuntimeError("expected all four native catalog and source tests")
    report = build / "ctest.xml"
    subprocess.check_call([*ctest, "--output-on-failure", "--output-junit", report])
    passed = [t.attrib["name"] for t in ET.parse(report).iter("testcase")
              if t.get("status") == "run" and not any(t.find(k) is not None for k in ("skipped", "failure", "error"))]
    if sorted(passed) != sorted(TESTS):
        raise RuntimeError("missing, skipped or failed native test")
    if probe:
        with tempfile.TemporaryDirectory(dir=folder) as cache:
            proxy = "http://127.0.0.1:1"
            env = dict(os.environ, VC_READER_CACHE_DIR=cache, HTTPS_PROXY=proxy,
                       https_proxy=proxy, NO_PROXY="", no_proxy="")
            result = subprocess.check_output([build / "cache_probe"], env=env)
            print(result.decode(), end="")
            if result != (HERE / "probe.expected").read_bytes():
                raise ValueError("unexpected loader output")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("villa", type=Path, help="local repository with the six source commits")
    parser.add_argument("output", type=Path, help="new directory for sources and builds")
    parser.add_argument("--fetch", action="store_true", help="create a new Villa repo with the pinned inputs")
    parser.add_argument("--run", action="store_true", help="also build and run the native tests")
    args = parser.parse_args()
    output = args.output.absolute()
    if args.fetch:
        fetch(args.villa)
    prepare(args.villa, output)
    if args.run:
        run(output / "pair", False)
        run(output / "trio", True)
