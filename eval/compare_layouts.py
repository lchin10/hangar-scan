"""Compare fixed-scanner layouts from config/layouts.yaml with full runs (survey + ICP, estimated poses).

python -m eval.compare_layouts mixed10 high10 high8 [--object STL] [--dwell S]
"""
import argparse

from run import mm, run

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("layouts", nargs="+")
    ap.add_argument("--object", default="data/b787_10.stl")
    ap.add_argument("--dwell", type=float)
    args = ap.parse_args()

    rows = [run(args.object, f"out/layouts/{name}", name, args.dwell) for name in args.layouts]
    print(f"\n{'layout':10s} {'units':>5s} {'dwell s':>7s} {'@100 mm':>8s} {'@3 mm':>6s} {'RMS':>8s} {'points':>10s} {'worst angle err deg':>20s}")
    for r in rows:
        s = r["score"]
        worst = max(u["estimate_angle_deg"] for u in r["units"])
        print(f"{r['layout']:10s} {len(r['units']):5d} {r['dwell_s']:7.0f} {s['coverage'][0.1] * 100:7.2f}% "
              f"{s['coverage'][0.003] * 100:5.2f}% {mm(s['rms_mm']):>8s} {r['output_points']:10,} {worst:20.3f}")
