"""Design study: cost, accuracy, coverage and scan time of several scanner designs, each with two Huskies.

python -m eval.compare_designs [--designs A B ...] [--objects STL ...]
Adds one line per run to out/designs/results.jsonl (finished runs are skipped, so it can be stopped and resumed),
then prints the table.
"""
import argparse
import contextlib
import io
import json
from pathlib import Path

import numpy as np
import yaml

from run import ROOT, load_config, run

STUDY = yaml.safe_load((ROOT / "config" / "designs.yaml").read_text(encoding="utf-8"))
RESULTS = ROOT / "out" / "designs" / "results.jsonl"


def cost(units):
    """Hardware price in USD. Left out because they are the same for every design: computer, network, survey, spares."""
    price = STUDY["prices"]
    scanners = {u["name"]: u.get("sensor", "livox_avia") for u in units}
    total = sum(price[s] + price["bracket"] for s in scanners.values()) + 2 * (price["husky_a300"] + price["livox_mid360"])
    if any("crane" in u for u in units):   # the bridge has to move
        total += price["crane_position"] + price["crane_inspection"]
    return total


if __name__ == "__main__":
    layouts = load_config()[2]
    ap = argparse.ArgumentParser()
    ap.add_argument("--designs", nargs="+", default=["crane_and_walls", "mixed10", *STUDY["layouts"]])
    ap.add_argument("--objects", nargs="+", default=["data/b787_10.stl"])
    args = ap.parse_args()
    RESULTS.parent.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(line) for line in RESULTS.read_text().splitlines()] if RESULTS.exists() else []
    for design in args.designs:
        for path in args.objects:
            name = Path(path).stem
            if any((r["design"], r["object"]) == (design, name) for r in rows):
                continue
            with contextlib.redirect_stdout(io.StringIO()):
                r = run(path, RESULTS.parent / f"{design}_{name}", design, replay=False)
            rows.append({"design": design, "object": name, "coverage": r["score"]["coverage"][0.1] * 100,
                         "coverage_3mm": r["score"]["coverage"][0.003] * 100, "rms_mm": r["score"]["rms_mm"],
                         "time_s": r["simulated_scan_time_s"], "collisions": len(r["collisions"]),
                         "pose_mm": max(u["estimate_pos_mm"] for u in r["units"]), "pose_deg": max(u["estimate_angle_deg"] for u in r["units"])})
            with RESULTS.open("a") as file:
                file.write(json.dumps(rows[-1]) + "\n")
            print(rows[-1], flush=True)

    print(f"\n{'design':18s} {'cost $':>8s} {'coverage':>9s} {'worst':>7s} {'@3 mm':>6s} {'RMS mm':>7s} {'time s':>7s} {'hits':>5s}   (means over objects)")
    for design in args.designs:
        mine = [r for r in rows if r["design"] == design and r["object"] in {Path(p).stem for p in args.objects}]
        mean = lambda key: np.mean([r[key] for r in mine])
        print(f"{design:18s} {cost(layouts[design]):8,} {mean('coverage'):8.1f}% {min(r['coverage'] for r in mine):6.1f}% "
              f"{mean('coverage_3mm'):5.2f}% {mean('rms_mm'):7.1f} {mean('time_s'):7.0f} {sum(r['collisions'] for r in mine):5d}")
