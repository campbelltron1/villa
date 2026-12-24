"""Download the picked tifxyz surfaces and print volume URLs. argv: metadata.json dest_dir"""
import gzip, hashlib, json, sys, urllib.request
from pathlib import Path

BASE = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
PICKS = {"PHerc0172": "20251207123912", "PHerc0332": "20240711124827", "PHerc0800": "20251028220042"}
raw = open(sys.argv[1], "rb").read()
d = json.loads(gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw)
out = {}
for sample, sid in PICKS.items():
    s = d["samples"][sample]
    seg = s["segments"][sid]
    entry = next(e for e in seg["data"] if e["type"] == "tifxyz")
    prefix = entry["origins"][0]["path"]
    dest = Path(sys.argv[2]) / sample
    dest.mkdir(parents=True, exist_ok=False)
    files = {}
    for name in ["meta.json", "x.tif", "y.tif", "z.tif", "mask.tif"]:
        try:
            body = urllib.request.urlopen(BASE + prefix + name, timeout=120).read()
        except urllib.error.HTTPError as e:
            if name == "mask.tif" and e.code in (403, 404):
                continue
            raise
        (dest / name).write_bytes(body)
        files[name] = hashlib.sha256(body).hexdigest()
    vid = seg["original_volume_id"]
    vol = s["volumes"][vid]
    paths = [o["path"] for e in vol.get("data", []) for o in e.get("origins", [])]
    out[sample] = {"segment": sid, "volume": vid, "long_id": vol["long_id"], "surface_prefix": prefix,
                   "files": files, "volume_paths": paths[:4]}
(Path(sys.argv[2]) / "picks.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
