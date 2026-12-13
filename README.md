# hangar-scan

**Try it:** https://lchin10-hangar-scan.hf.space (upload an STL or use the sample, no account needed)

Autonomous scan of an unknown object in the GMR challenge hangar. Outputs one stitched point cloud (.ply) in the hangar world frame.

## Setup

Python 3.14 (local install).

```
python -m pip install -r requirements.txt
```

## Commands

| Command | What it does |
|---|---|
| `python -m eval.score CLOUD.ply [--object data/b787_10.stl]` | Coverage @3 mm and @100 mm, RMS, per-sensor coverage (judge-side scorer) |
| `python app.py` | Web page at http://127.0.0.1:7860: three steps (Upload, Scan, Results) ending in a 3D replay of the scan (or a button that opens a finished 787 scan at once, if `example/` exists), headline numbers, the `scan.ply` download and, folded away, the scanner pose table and run log |
| `python run.py [--object STL] [--out DIR]` | One full mission: scan from walls and crane until nothing new appears, go on from the crane while it drives as far as the object needs and while two robots plan their own routes and scan, localize (scanners: survey + ICP, robots: odometry + ICP), merge, collision check. Writes `out/scan.ply`, `out/replay.html` (3D replay with the scanners, their survey markers, the moving crane and both Husky robots, collisions in red, open in a browser with internet access) and `out/run_log.json` (pose error per scanner and robot before/after ICP, battery used and recharge time, every collision with time and touching parts, score) |
| `python run.py --out example` | Saves the finished 787 scan behind the page's example button (not in git; the deploy makes its own) |
| `python -m eval.compare_designs [--designs A B] [--objects STL ...]` | Full run per scanner design, then a table of cost, coverage, RMS and scan time. Finished runs are kept in `out/designs/results.jsonl` and skipped; delete that file after changing the code |
| `python space/deploy.py` | Uploads the app to the Hugging Face Space (needs `hf auth login`); the Space rebuilds in about 90 s. GitHub Actions does this on every push to `main` once the tests pass (`.github/workflows/deploy.yml`, needs the secret `HF_TOKEN`) |
| `python -m pytest` | Isolation guard, scorer vs GMR's sample card, Avia noise/FOV/mounts, how far the crane drives and what its bridge does to scans, survey + ICP localization, Husky speed limits, Mid-360 on a driving robot, robot path from odometry + ICP, floor map and route planner, collision check, web app end to end |

## Input

One object STL, in metres, already placed in the hangar frame (origin at floor centre, z up). The run rejects an STL that has no triangles or lies outside the hangar.

## Config

- `config/sensors.yaml`: sensor specs, derated noise, datasheet links (Rule 02).
- `config/system.yaml`: chosen layout, survey error, crane speed and point rate, ground robot speed limits and battery, parking spots, lidar mount and odometry errors, planner margins, localization and merge parameters. One config for every object (Rule 10).
- `config/layouts.yaml`: where the scanners hang. `crane_and_walls` is used: two Mid-360s on the bridge crane, four on the long walls, one Avia on each end wall. Edit a mount here, then compare.
- `config/designs.yaml`: the runners-up of the design study and the prices.

## Third-party models

`viewer/models/husky_a300.json` is Clearpath Robotics' official Husky A300 model (`clearpath_common`, BSD-3-Clause, licence in `viewer/models/husky_a300.LICENSE`), reduced for the browser by `viewer/models/build_husky.py`.

`viewer/models/livox_mid360.json` and `viewer/models/livox_avia.json` are our own drawings from the dimensions in Livox's manuals (`build_mid360.py` and `build_avia.py` next to them).

## AI disclosure

Built with Claude Code (Anthropic) as a coding assistant (Rule 14).
