"""One-time tool: our own 3D model of the SICK DL100 laser distance sensor, drawn from the drawing in its datasheet (p. 5).

python viewer/models/build_dl100.py   ->   viewer/models/sick_dl100.json

69.4 x 82.5 x 100.2 mm housing with the window in front, the display and four round connectors on top, and the plate
that holds it on the wall. Origin = where the laser leaves the front window. x forward, y left, z up.
"""
import json
from pathlib import Path

import numpy as np
import trimesh

from build_husky import pack

STEP_M = 0.0001
LENGTH, WIDTH = 0.1002, 0.0694
BOTTOM, LID, TOP = -0.0343, 0.033, 0.0482   # heights from the laser beam; 82.5 mm in all, the top 15.2 mm are the connectors
BLUE, DARK, GLASS, METAL, RED = (0.0, 0.32, 0.62), (0.10, 0.10, 0.11), (0.03, 0.03, 0.06), (0.62, 0.64, 0.66), (0.75, 0.08, 0.06)


def block(low, high):
    low, high = np.array(low), np.array(high)
    return trimesh.creation.box(high - low, trimesh.transformations.translation_matrix((low + high) / 2))


def round_part(radius, low, high, x, y):
    return trimesh.creation.cylinder(radius, high - low, sections=24).apply_translation((x, y, (low + high) / 2))


half = WIDTH / 2
housing = block((-LENGTH, -half, BOTTOM), (-0.001, half, LID))
window = block((-0.001, -half + 0.004, BOTTOM + 0.004), (0, half - 0.004, LID - 0.004))
panel = block((-0.048, -0.027, LID), (-0.008, 0.027, LID + 0.006))
display = block((-0.030, -0.018, LID + 0.006), (-0.018, 0.012, LID + 0.007))
label = block((-0.045, half, -0.026), (-0.015, half + 0.0005, 0.024))
connectors = trimesh.util.concatenate([round_part(0.0075, LID, TOP, x, y) for x in (-0.0646, -0.0876) for y in (-0.0165, 0.0165)])
holder = trimesh.util.concatenate([block((-0.130, -0.030, BOTTOM - 0.005), (-0.030, 0.030, BOTTOM)),
                                   block((-0.130, -0.060, -0.080), (-0.125, 0.060, 0.060))])

parts = [(housing, BLUE), (window, GLASS), (panel, DARK), (display, RED), (label, METAL), (connectors, METAL), (holder, METAL)]
sensor = np.vstack([mesh.vertices for mesh, _ in parts[:4] + parts[5:6]])
print("size mm", np.round(np.ptp(sensor, axis=0) * 1000, 1), "(datasheet: 100.2 x 69.4 x 82.5)  triangles", sum(len(m.faces) for m, _ in parts))
model = {"name": "SICK DL100", "source": "own drawing from the SICK DL100 datasheet", "step": STEP_M,
         "body": [pack(mesh.triangles, colour, STEP_M) for mesh, colour in parts]}
(Path(__file__).resolve().parent / "sick_dl100.json").write_text(json.dumps(model), encoding="utf-8")
