"""One-time tool: our own 3D model of the Livox Avia, drawn from the dimensions in its user manual (p. 16 and 22).

python viewer/models/build_avia.py   ->   viewer/models/livox_avia.json

Drawn fresh for the same reason as the Mid-360: 91 x 61.2 x 64.8 mm housing with cooling ribs on both sides, a dark
window in front, the round connector on the left side. Origin = the sensor's point cloud origin: middle of the front
face. x forward, y left, z up.
"""
import json
from pathlib import Path

import numpy as np
import trimesh

from build_husky import pack

STEP_M = 0.0001
LENGTH, WIDTH, HEIGHT = 0.091, 0.0612, 0.0648
DARK, GREY, GLASS, METAL = (0.13, 0.13, 0.14), (0.24, 0.25, 0.26), (0.02, 0.02, 0.05), (0.62, 0.64, 0.66)
RIB = 0.0015   # how far the ribs stand out of the core


def block(size, centre):
    return trimesh.creation.box(size, trimesh.transformations.translation_matrix(centre))


core = block((LENGTH - 0.001, WIDTH - 2 * RIB, HEIGHT), (-LENGTH / 2 - 0.0005, 0, 0))
ribs = trimesh.util.concatenate([block((LENGTH - 0.012, RIB, 0.0036), (-LENGTH / 2, side * (WIDTH - RIB) / 2, z))
                                 for side in (1, -1) for z in np.linspace(-0.027, 0.027, 10)])
frames = trimesh.util.concatenate([block((0.006, WIDTH, HEIGHT), (x, 0, 0)) for x in (-0.004, -LENGTH + 0.003)])
window = block((0.001, 0.054, 0.052), (-0.0005, 0, -0.002))
sideways = trimesh.transformations.rotation_matrix(np.pi / 2, (1, 0, 0))
connector = trimesh.util.concatenate([block((0.019, 0.004, 0.019), (-LENGTH + 0.0135, WIDTH / 2 + 0.002, -0.0005)),
                                      trimesh.creation.cylinder(0.007, 0.0103, transform=sideways, sections=24).apply_translation(
                                          (-LENGTH + 0.0135, WIDTH / 2 + 0.0092, -0.0005))])

parts = [(core, DARK), (ribs, GREY), (frames, GREY), (window, GLASS), (connector, METAL)]
everything = np.vstack([mesh.vertices for mesh, _ in parts])
print("size mm", np.round(np.ptp(everything, axis=0) * 1000, 1), "(manual: 91 x 75.6 with connector x 64.8)  triangles", sum(len(m.faces) for m, _ in parts))
model = {"name": "Livox Avia", "source": "own drawing from the Livox Avia user manual", "step": STEP_M,
         "body": [pack(mesh.triangles, colour, STEP_M) for mesh, colour in parts]}
(Path(__file__).resolve().parent / "livox_avia.json").write_text(json.dumps(model), encoding="utf-8")
