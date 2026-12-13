# hangar-scan

**Try it:** https://lchin10-hangar-scan.hf.space (upload an STL or use the sample, no account needed)

The link works in background mode: each scan gets a private link, shown when it starts. Close the page if you like, open the link later, and download the point cloud and the run log there. Results are kept until the server restarts (the last 50 scans).

Autonomous scan of an unknown object in the GMR challenge hangar. Outputs one stitched point cloud (.ply) in the hangar world frame.

## The system

Ten low-cost lidars, all real products with simulated errors worse than their datasheets:

- **Walls:** four Livox Mid-360 on the long walls and one Livox Avia on each end wall find the object in 4 s.
- **Crane:** two Mid-360 under the bridge see the upper surfaces while the bridge drives as far as the object needs.
- **Floor:** two Clearpath Husky A300, one Mid-360 each, plan their own routes and scan the undersides.

A SICK DL100 laser on the end wall measures where the crane bridge stands. With it we use 11 of the 20 allowed sensors.

Bill of materials ($93,219, range $78,789 to $132,768) and system write-up: [bom/hangar-scan-bom.pdf](bom/hangar-scan-bom.pdf).
Every design choice with its reason: [DECISIONS.md](DECISIONS.md).

| Object | Coverage @100 mm | Most possible | Same, above 9 cm | Simulated scan time | RMS |
|---|---|---|---|---|---|
| Boeing 787-10 (GMR's sample) | 99.4 to 99.8% | 100% | 99.9% | 167 to 236 s | 23 to 24 mm |
| 787 turned by 90 deg | 99.2% | 100% | 99.9% | 177 s | 29 mm |
| Jet, 17 x 20 x 5 m | 99.7% | 100% | 99.7% | 185 s | 26 mm |
| Helicopter, 7.3 x 5.4 x 3.2 m | 98.9% | 100% | 98.9% | 139 s | 29 mm |
| Box, 1 m | 82.2% | 89.7% | 85.4% | 77 s | 29 mm |
| Flange, 0.7 m | 67.2% | 100% | 71.7% | 80 s | 27 mm |

Same settings for every object. No collisions in 24 runs: 12 of the 787 (three robot speeds and one robot instead of two, three random seeds each) and one for each of 12 other objects.
"Most possible" is the highest coverage any lidar could reach (`python -m eval.visible OBJECT.stl`). The next column leaves out points in the lowest 9 cm, which a lidar with 3 cm noise cannot tell from the floor.

If an object stands in the marked keep-out zone (0.85 m radius) around a robot's parking spot, that robot is not used. The page, the replay and the run log say so.

## Setup

Python 3.12 or newer (tested with 3.12 on Linux and 3.14 on Windows).

```
python -m pip install -r requirements.txt
```

## Scan an object

```
python run.py --object path/to/object.stl --out out
```

Takes one to four minutes on a laptop (about six for an aircraft on the public page). The stitched cloud is `out/scan.ply`. Open `out/replay.html` in a browser to watch the scan in 3D.
Without `--object` it scans the sample 787. `python app.py` opens the same thing as a web page.

## How the code is split

| Folder | Side | Holds |
|---|---|---|
| `pipeline/` | autonomy | Finds the object, plans routes, localizes, merges. Knows only the hangar STL and sensor readings |
| `sim/` | truth | Casts the beams on the object, adds noise, moves robots, checks collisions |
| `eval/` | truth | Scores the finished cloud against the object |
| `run.py` | both | The only module that connects the two sides |
| `viewer/`, `replay.py`, `app.py` | display | 3D replay and web page |

`tests/test_isolation.py` fails if `pipeline/` imports the truth side or loads any mesh but the hangar (Rule 07).

## Commands

| Command | What it does |
|---|---|
| `python -m eval.score CLOUD.ply [--object data/b787_10.stl]` | Coverage @3 mm and @100 mm, RMS, per-sensor coverage (judge-side scorer) |
| `python -m eval.visible OBJECT.stl [...]` | Highest coverage any lidar could reach on an object (judge-side) |
| `python app.py` | Web page at http://127.0.0.1:7860: three steps (Upload, Scan, Results) ending in a 3D replay of the scan (or a button that opens a finished 787 scan at once, if `example/` exists), headline numbers, the `scan.ply` download and, folded away, the scanner pose table and run log. Each scan runs in its own process and has a private link (`?run=...`) |
| `python run.py [--object STL] [--out DIR]` | One full mission: scan from walls and crane until nothing new appears, go on from the crane while it drives as far as the object needs and while two robots plan their own routes and scan, localize (scanners: survey + ICP, robots: odometry + ICP), merge, collision check. Writes `out/scan.ply`, `out/replay.html` (3D replay with the scanners, their survey markers, the moving crane and both Husky robots, collisions in red, running counts of surface covered and points, open in a browser with internet access) and `out/run_log.json` (pose error per scanner and robot before/after ICP, battery used and recharge time, every collision with time and touching parts, score) |
| `python run.py --out example` | Saves the finished 787 scan behind the page's example button (not in git; the deploy makes its own) |
| `python -m eval.compare_designs [--designs A B] [--objects STL ...]` | Full run per scanner design, then a table of cost, coverage, RMS and scan time. Finished runs are kept in `out/designs/results.jsonl` and skipped; delete that file after changing the code |
| `python space/deploy.py` | Uploads the app to the Hugging Face Space (needs `hf auth login`); the Space rebuilds in about 90 s. GitHub Actions does this on every push to `main` once the tests pass (`.github/workflows/deploy.yml`, needs the secret `HF_TOKEN`) |
| `python bom/build_bom.py example/run_log.json` | Prints `bom/hangar-scan-bom.pdf` from `bom/bom.csv` and `bom/writeup.md` (needs Chrome or Edge) |
| `python -m pytest` | Isolation guard, scorer vs GMR's sample card, coverage over time, Avia noise/FOV/mounts, how far the crane drives and what its bridge does to scans, survey + ICP localization, Husky speed limits, Mid-360 on a driving robot, robot path from odometry + ICP, floor map and route planner, collision check, web app end to end, private links, a scan with only the files that the deploy uploads |

## Input

One object STL, in metres, already placed in the hangar frame (origin at floor centre, z up). The run rejects an STL that has no triangles or lies outside the hangar.

## Config

- `config/sensors.yaml`: sensor specs, derated noise, datasheet links (Rule 02).
- `config/system.yaml`: chosen layout, survey error, crane speed and point rate, ground robot speed limits and battery, parking spots, lidar mount and odometry errors, planner margins, localization and merge parameters. One config for every object (Rule 10).
- `config/layouts.yaml`: where the scanners hang. `crane_and_walls` is used: two Mid-360s on the bridge crane, four on the long walls, one Avia on each end wall. Edit a mount here, then compare.
- `config/designs.yaml`: the runners-up of the design study and the prices.

## Third-party models

`viewer/models/husky_a300.json` is Clearpath Robotics' official Husky A300 model (`clearpath_common`, BSD-3-Clause, licence in `viewer/models/husky_a300.LICENSE`), reduced for the browser by `viewer/models/build_husky.py`.

`viewer/models/livox_mid360.json`, `livox_avia.json` and `sick_dl100.json` are our own drawings from the dimensions in the Livox manuals and the SICK datasheet (`build_mid360.py`, `build_avia.py` and `build_dl100.py` next to them).

## AI disclosure

Built with Claude Code (Anthropic) as a coding assistant (Rule 14).
