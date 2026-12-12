# Design decisions

One line per decision: what, and why.

- 2026-12-11 Python: local install (3.14), no venv; open3d 0.20 and rerun-sdk install cleanly on it. Pin the HF Space Python later.
- 2026-12-11 Layout: meshes + GMR sample cloud in `data/` (committed, judges run locally), brief PDFs in `docs/brief/` (gitignored).
- 2026-12-11 Scorer: 1M area-uniform surface samples (fixed seed), point-to-mesh distance via open3d RaycastingScene, coverage via KD-tree. Reproduces GMR card: 10.87% @100 mm (card 10.9), 0.14% @3 mm (card 0.13), Gocator alone 10.83% (card 10.8).
- 2026-12-11 RMS: over all accepted points (<= 100 mm), as the brief says 3-100 mm points count in RMS.
- 2026-12-11 Isolation: AST test forbids `pipeline/` from importing sim/eval/run or naming any .stl but the hangar.
- 2026-12-11 Fixed sensors: 10 Livox Avia, mixed heights on 6 m and 12 m catwalks around the perimeter, for view-angle variety (Lukas's choice over 8 at 12 m).
- 2026-12-11 Fixed aim, no pan-tilt: cheapest, nothing extra to move or show; revisit only if coverage shows a clear gap.
- 2026-12-11 Fixed-sensor poses: total-station survey prior with simulated error, refined at run time by ICP of each unit's hangar points onto the hangar STL map. Details below.
- 2026-12-11 Avia noise (derated): range sigma 3 cm (datasheet 2 cm @20 m), angle sigma 0.05 deg (datasheet upper bound used as 1 sigma). Superseded below: range sigma now grows with range.
- 2026-12-11 Avia scan pattern: directions uniform inside the FOV ellipse (rosette fills a near-round area, not the box corners). Density grows with dwell.
- 2026-12-11 Avia noise applied physically: beam leaves at commanded angle + noise, sensor reports commanded angle; range gets additive noise.
- 2026-12-11 Avia blind zone 1 m: not on datasheet, conservative assumption. Max range 190 m (worst listed case: 10% reflectivity, 100 klx).
- 2026-12-11 Avia mounts: rail-clamp bracket 0.22 m inboard of the guardrail face, 0.25 m above top rail (z 13.35 / 7.35). 6 units on 12 m deck (4 corners + mid short walls), 4 on 6 m deck (long walls at x = +-13.3, aimed straight across).
- 2026-12-11 Shared `cloud_io.py` (PLY read/write) at repo root, so pipeline can write output without importing eval or sim.
- 2026-12-11 Avia range noise grows with range: sigma(r) = 3 cm * max(1, r / 20 m), because beam footprint and weak echoes grow with range and the datasheet only states precision at 20 m. Plus 0.3% outliers (mixed pixels at edges, dust), random range in front of the true hit. Reasons in config/sensors.yaml.
- 2026-12-11 Layouts live in config/layouts.yaml as catwalk rail mounts (wall, position along it, deck, aim), so a move is one edit. `eval.compare_layouts` runs the full pipeline per layout.
- 2026-12-11 Layout: mixed10 chosen. Full runs on the 787, 10 s dwell: mixed10 86.6%, high10 (same spots, all on the 12 m deck) 77.4%, high8 75.8% @100 mm. Likely reason: 6 m units see lower surfaces that 12 m units look down past (not checked per region yet).
- 2026-12-11 Survey error model: position 3 mm (total station on 3 bracket prisms), orientation 0.3 deg (prisms only 0.3 m apart plus the Avia's IMU; 0.03 deg was not realistic). 0.3 deg is 26 cm at 50 m, so run-time ICP is needed.
- 2026-12-11 ICP solves orientation only; position stays at the survey value. Full 6-DoF ICP slid 0.5 m along x for units whose view of the end walls the object blocks (nothing else pins x).
- 2026-12-11 Yaw grid search (+-3 sigma, 0.1 deg steps) before ICP: yaw relies on far, cluttered vertical surfaces, and plain ICP got stuck 0.5 deg off for one unit.
- 2026-12-11 ICP is kept only if it lowers the capped map RMS on held-out returns; otherwise the survey pose is used. Every unit's pose error before and after is logged in out/run_log.json.
- 2026-12-11 Result, 787, mixed10, 10 s: all units end within 0.009 deg and 7 mm of truth. Coverage 86.6% @100 mm, the same as with true poses (86.6%), so pose error costs nothing; range noise is the limit. RMS 39 mm.
- 2026-12-11 Merge: drop returns within max(15 cm, 3 sigma(range)) of the hangar map, drop returns with < 3 neighbours in 10 cm, then average per 3 cm voxel (2.7 M points, ~35 MB).
- 2026-12-11 Web app: Gradio (`app.py`), calls the same `run()` as the command line, no settings on the page (Rule 10). One mission at a time (about 1.5 GB peak memory), up to 10 waiting, uploads capped at 200 MB, one output folder per run.
- 2026-12-12 Web page layout: one guided flow (Upload, Scan, Results) that shows only the current step, plain words with the exact term in small text, pose table and run log folded away. Kept Gradio with a small stylesheet instead of a custom frontend: upload, queue and progress already work, and the saved hours go to the ground robots.
- 2026-12-11 Open access: the page has no login because judges need a plain link. The queue and the upload cap limit abuse.
- 2026-12-11 Input check: an object larger than the hangar or centred outside it is rejected with a message (usually an STL in millimetres). We never rescale or move it, because a guess could put the cloud in the wrong frame.
- 2026-12-11 Merge drops returns closer than 3 m to their own sensor. Beams are dense there, so random outliers bunched up and passed the neighbour test (73 false points with no visible object). 787 score unchanged.
- 2026-12-11 Known limit: a 5 cm part on the floor is not found, because returns within 15 cm of the hangar map are dropped. The run ends with "No object found" and an empty .ply. A 0.5 x 0.3 x 0.4 m box scores 70.9% @100 mm. Close-range ground robots (M3) should help.
- 2026-12-12 3D replay: own three.js page (`viewer/template.html`) filled by `replay.py`, instead of Rerun. Rerun's Gradio component needs Gradio 6 and brings upload tooling we do not use; one HTML file works both in the app and by double click. It shows at most 200,000 points, the .ply keeps all. Scanner markers are placeholders until we have product models we may redistribute (Rule 16).
- 2026-12-12 Gradio pinned to 5.50.0: Gradio 6 removes parameters `app.py` uses, so an open version range could break a fresh install.
- 2026-12-12 Hosting: Hugging Face PRO Space on CPU Basic (2 vCPU, 16 GB), $9 for one month. A free account cannot host it: CPU Spaces need PRO, and free ZeroGPU Spaces need an account older than 30 days. PRO also allows the app to be public while the Space code stays hidden (Rule 12). Measured there: 787 in about 60 s, 1.8 GB peak memory, same scores as the laptop. It sleeps after 48 h without visits and wakes on the next visit.
- 2026-12-12 Outlier filter in merge uses scipy's nearest-neighbour search instead of Open3D's radius filter. It keeps exactly the same points (3,977,347 of 4,065,181 on the 787) but only looks for the third neighbour, not all of them: 66 s down to 12 s on 2 CPUs, and 100 s down to 60 s for a full run on the Space.
- 2026-12-12 Stayed on the free 2 vCPU hardware. 8 vCPU costs $0.03/hour, and run time on the server does not count in the score (only simulated scan time does). Check again once the robots are in.
- 2026-12-12 Auto-deploy: GitHub Actions runs the tests on every push to main and uploads to the Space only if they pass, so a broken commit never reaches the judges' link.
