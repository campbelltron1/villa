"""Check both catalog sessions and compute paired timing ratios. Optional argument: new benchmark workdir."""
import argparse
import json
import math
import re
from pathlib import Path
from statistics import median

CELLS = ("c0800", "c0332", "c0172")
STEPS = ("base", "nudge", "undo1", "brush", "undo2", "large", "undo3")
RATIOS = {"ABCD": ("AD", "AB", "DB", "BC"), "ABDE": ("AD", "AB", "DB", "AE", "ED", "EB")}


def read_rows(methods, workdir):
    if workdir is None:
        paths = [Path(__file__).with_name(methods + ".jsonl")]
    else:
        paths = [workdir / "work" / methods / cell / "results.jsonl" for cell in CELLS]
    return [json.loads(line) for path in paths for line in path.read_text().splitlines()]


def check(methods, rows):
    """Each matched group contains the four methods at one geometry in one repeat."""
    expected = len(CELLS) * 6 * len(STEPS) * len(methods)
    if len(rows) != expected:
        raise ValueError(f"{methods}: expected {expected} rows, found {len(rows)}")
    groups = {(cell, step): [] for cell in CELLS for step in STEPS if step != "base"}
    outputs = {}
    records = iter(rows)
    for cell in CELLS:
        for repeat in range(1, 7):
            order = methods if repeat % 2 else methods[::-1]
            for step in STEPS:
                group = {}
                for method in order:
                    row = next(records)
                    key = (cell, repeat, step, order, method)
                    if tuple(row[k] for k in ("cell", "repeat", "step", "order", "method")) != key:
                        raise ValueError(f"missing or out of order: {key}")
                    seconds = row["seconds"]
                    if not math.isfinite(seconds) or seconds <= 0 or row["new_ct_files"] != 0:
                        raise ValueError(f"invalid timing or CT file count changed: {key}")
                    digest = row["tree_sha256"]
                    if not re.fullmatch("[0-9a-f]{64}", digest) or row["files"] <= 0 or row["equal_to_A"] is not True:
                        raise ValueError(f"invalid or unequal manifest: {key}")
                    # All undos must restore the original geometry, even across repeats.
                    geometry = (cell, "base" if step.startswith("undo") else step)
                    output = (row["files"], digest)
                    if outputs.setdefault(geometry, output) != output:
                        raise ValueError(f"file count or digest changed: {key}")
                    group[method] = row
                if step != "base":
                    groups[cell, step].append(group)
    return groups


def report(methods, groups, exclude_slowed=False):
    medians = {pair: [] for pair in RATIOS[methods]}
    for key, repeats in groups.items():
        if exclude_slowed:
            repeats = [g for g in repeats if not any(r["slowed"] for r in g.values())]
        if not repeats:
            raise ValueError(f"no complete repeats at {key}")
        for pair, values in medians.items():
            x, y = pair
            values.append(median(g[x]["seconds"] / g[y]["seconds"] for g in repeats))
    label = "excluding flagged groups" if exclude_slowed else "all repeats"
    print(f"{methods}, {label}, {len(groups)} step medians")
    print("  ".join(f"{x}/{y} {median(values):.3f}" for (x, y), values in medians.items()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workdir", nargs="?", type=Path)
    args = parser.parse_args()
    for methods in RATIOS:
        rows = read_rows(methods, args.workdir)
        groups = check(methods, rows)
        print(f"{methods}: {len(rows)} rows checked, matching output digests, no net CT file additions")
        report(methods, groups)
        if args.workdir is None:
            print(f"{sum(r['slowed'] for r in rows)} flagged renders including initial exports")
            report(methods, groups, exclude_slowed=True)
