"""Apply the data rule in README.md to a catalog snapshot (argv[1]) and print the picks."""
import gzip, json, sys

raw = open(sys.argv[1], "rb").read()
d = json.loads(gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw)
for sample_id in sorted(d["samples"]):
    s = d["samples"][sample_id]
    kind = s.get("properties", {}).get("type") or s.get("type")
    volumes = s.get("volumes", {})
    rows = []
    for sid, seg in s.get("segments", {}).items():
        p = seg.get("properties", {})
        vid = seg.get("original_volume_id")
        vol = volumes.get(vid)
        tifxyz = [e for e in seg.get("data", []) if e.get("type") == "tifxyz"]
        if not tifxyz or vol is None or not p.get("width") or not p.get("height"):
            continue
        um = vol.get("properties", {}).get("pixel_size_um")
        if um is None or not 7.5 <= um <= 10:
            continue
        rows.append((p["width"] * p["height"], sid, p["width"], p["height"], vid, um,
                     [o.get("path") for o in tifxyz[0].get("origins", [])]))
    if rows:
        rows.sort()
        pick = rows[(len(rows) - 1) // 2]
        print(sample_id, kind, "eligible", len(rows), "lower-median", pick[1], pick[2], "x", pick[3], pick[4], pick[5], pick[6])
