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
