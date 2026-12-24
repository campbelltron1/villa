"""Summarize timings into summary.json, TABLE.md and panels/. usage: summarize.py WORKDIR (rerunnable)"""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

W = Path(sys.argv[1])
CELLS = ["c0800", "c0332", "c0172"]
STEPS = ["base", "nudge", "undo1", "brush", "undo2", "large", "undo3"]
summary, table = {}, ["| Cell | Step | n | A s | B s | C s | A/C median (range) | A/B median | B/C median | Reused | Equal |",
                      "|---|---|---|---|---|---|---|---|---|---|---|"]
for cell in CELLS:
    path = W / "work" / cell / "results.jsonl"
    if not path.exists():
        table.append(f"| {cell} | NO RESULTS | | | | | | | | | | |")
        continue
    rows = [json.loads(r) for r in path.read_text().splitlines()]
    for step in STEPS:
        reps = {}
        for r in rows:
            if r["step"] == step:
                reps.setdefault(r["repeat"], {})[r["method"]] = r
        reps = {k: v for k, v in reps.items() if len(v) == 3}
        if not reps:
            continue

        def stats(sel):
            if not sel:
                return None
            t = {m: np.array([v[m]["seconds"] for v in sel]) for m in "ABC"}
            out = {m: float(np.median(t[m])) for m in "ABC"}
            for a, b in ("AC", "AB", "BC"):
                q = t[a] / t[b]
                out[a + b] = [float(np.median(q)), float(q.min()), float(q.max())]
            return dict(n=len(sel), **out)

        every = list(reps.values())
        s = dict(all=stats(every), equal=all(x["equal_to_A"] for v in every for x in v.values()),
                 new_ct=sum(x["new_ct_files"] for v in every for x in v.values()),
                 reused=sorted({(v["C"]["inherited"], v["C"]["tiles"]) for v in every}),
                 files=sorted({x["files"] for v in every for x in v.values()}),
                 max_load=max(x["load"][0] for v in every for x in v.values()))
        summary[f"{cell}/{step}"] = s
        a = s["all"]
        table.append(f"| {cell} | {step} | {a['n']} | {a['A']:.2f} | {a['B']:.2f} | {a['C']:.2f} | {a['AC'][0]:.2f} ({a['AC'][1]:.2f}-{a['AC'][2]:.2f}) "
                     f"| {a['AB'][0]:.2f} | {a['BC'][0]:.2f} | {', '.join(f'{i}/{n}' for i, n in s['reused'])} | {s['equal']} |")
    (W / "panels").mkdir(exist_ok=True)
    for step in ("brush", "large"):
        npz, rec = W / "work" / cell / f"panel-{step}.npz", W / "work" / cell / f"receipt-{step}.json"
        if not npz.exists() or not rec.exists():
            continue
        z, receipt = np.load(npz), json.loads(rec.read_text())
        full, inc = z["full"], z["incremental"]
        diff = (full != inc).astype(np.uint8) * 255
        reuse = np.stack([full // 2] * 3, -1)
        kept = set(receipt["inherited"])
        for key in receipt["tiles"]:
            y, x = (int(v) * 128 for v in key.split("/")[-2:])
            reuse[y:y + 128, x:x + 128, 1 if key in kept else 0] |= 128
        tiles = []
        for name, im in (("Existing full render", full), ("Incremental render", inc), (f"Differing pixels: {int((diff > 0).sum())}", diff),
                         (f"Green: reused {len(kept)}/{len(receipt['tiles'])}, red: rendered again", reuse)):
            im = Image.fromarray(im).convert("RGB")
            im.thumbnail((700, 700))
            card = Image.new("RGB", (im.width, im.height + 26), "white")
            card.paste(im, (0, 26))
            ImageDraw.Draw(card).text((4, 5), name, fill="black", font_size=15)
            tiles.append(card)
        sheet = Image.new("RGB", (sum(t.width + 8 for t in tiles), max(t.height for t in tiles)), "white")
        x = 0
        for t in tiles:
            sheet.paste(t, (x, 0)); x += t.width + 8
        sheet.save(W / "panels" / f"{cell}-{step}.png")
(W / "summary.json").write_text(json.dumps(summary, indent=1))
(W / "TABLE.md").write_text("\n".join(table) + "\n")
print("\n".join(table))
