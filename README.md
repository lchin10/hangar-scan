# hangar-scan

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
| `python run.py [--object STL] [--out DIR]` | One full mission: scan, localize (survey + ICP), merge. Writes `out/scan.ply` and `out/run_log.json` (pose error per unit before/after ICP, score) |
| `python -m eval.compare_layouts mixed10 high10 high8` | Full run per scanner layout, coverage table. Results in `out/layouts/<name>/` |
| `python -m pytest` | Isolation guard, scorer vs GMR's sample card, Avia noise/FOV/mounts, survey + ICP localization |

## Config

- `config/sensors.yaml`: sensor specs, derated noise, datasheet links (Rule 02).
- `config/system.yaml`: chosen layout, survey error, localization and merge parameters. One config for every object (Rule 10).
- `config/layouts.yaml`: fixed-scanner layouts. Edit a mount (wall, position, deck, aim) here, then compare.

## AI disclosure

Built with Claude Code (Anthropic) as a coding assistant (Rule 14).
