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
| `python app.py` | Web page at http://127.0.0.1:7860: three steps (Upload, Scan, Results) ending in a 3D replay of the scan, headline numbers, the `scan.ply` download and, folded away, the scanner pose table and run log |
| `python run.py [--object STL] [--out DIR]` | One full mission: scan, localize (survey + ICP), merge. Writes `out/scan.ply`, `out/replay.html` (3D replay with the scanners and both Husky robots driving, open in a browser with internet access) and `out/run_log.json` (pose error per unit before/after ICP, score) |
| `python -m eval.compare_layouts mixed10 high10 high8` | Full run per scanner layout, coverage table. Results in `out/layouts/<name>/` |
| `python space/deploy.py` | Uploads the app to the Hugging Face Space (needs `hf auth login`); the Space rebuilds in about 90 s. GitHub Actions does this on every push to `main` once the tests pass (`.github/workflows/deploy.yml`, needs the secret `HF_TOKEN`) |
| `python -m pytest` | Isolation guard, scorer vs GMR's sample card, Avia noise/FOV/mounts, survey + ICP localization, Husky speed limits and wall clearance, web app end to end |

## Input

One object STL, in metres, already placed in the hangar frame (origin at floor centre, z up). The run rejects an STL that has no triangles or lies outside the hangar.

## Config

- `config/sensors.yaml`: sensor specs, derated noise, datasheet links (Rule 02).
- `config/system.yaml`: chosen layout, survey error, ground robot speed limits and routes, localization and merge parameters. One config for every object (Rule 10).
- `config/layouts.yaml`: fixed-scanner layouts. Edit a mount (wall, position, deck, aim) here, then compare.

## Third-party models

`viewer/models/husky_a300.json` is Clearpath Robotics' official Husky A300 model (`clearpath_common`, BSD-3-Clause, licence in `viewer/models/husky_a300.LICENSE`), reduced for the browser by `viewer/models/build_husky.py`.

## AI disclosure

Built with Claude Code (Anthropic) as a coding assistant (Rule 14).
