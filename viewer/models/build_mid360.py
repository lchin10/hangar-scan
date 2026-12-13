"""One-time tool: our own 3D model of the Livox Mid-360, drawn from the dimensions in its user manual (p. 9 and 19).

python viewer/models/build_mid360.py   ->   viewer/models/livox_mid360.json

Livox offers a CAD file but its terms do not allow passing it on, so this is drawn fresh: 65 x 65 mm finned housing,
collar, 60 mm high dome with a flat top, side connector out to 73 mm, plus our mounting post and base plate.
Origin = the sensor's point cloud origin, 47 mm above its base. z up, x forward.
"""
import json
from pathlib import Path

import numpy as np
import trimesh

from build_husky import pack

STEP_M = 0.0001
ORIGIN_M = 0.047
PLATE_M, POST_M = 0.003, 0.200    # base plate (manual asks for >= 3 mm thick, >= 10,000 mm2) and post below it
BLACK, GREY, GLASS, ALUMINIUM = (0.09, 0.09, 0.10), (0.20, 0.21, 0.22), (0.03, 0.03, 0.06), (0.62, 0.64, 0.66)


def rounded(width, radius, low, high):
    """Square block with rounded vertical edges."""
    c, a = width / 2 - radius, np.linspace(0, 2 * np.pi, 33)
    ring = np.vstack([np.column_stack([sx * c + radius * np.cos(a), sy * c + radius * np.sin(a)]) for sx in (1, -1) for sy in (1, -1)])
    return trimesh.convex.convex_hull(np.vstack([np.column_stack([ring, np.full(len(ring), z)]) for z in (low, high)]))


def turned(profile):
    """Solid of revolution about z from (radius, height) pairs in metres."""
    return trimesh.creation.revolve(np.array(profile), sections=40)


def fins():
    """Nine upright cooling ribs per side."""
    blocks = []
    for side in range(4):
        for offset in np.linspace(-0.026, 0.026, 9):
            rib = trimesh.creation.box((0.0025, 0.0032, 0.026))
            rib.apply_translation((0.0313, offset, 0.0175))
            rib.apply_transform(trimesh.transformations.rotation_matrix(side * np.pi / 2, (0, 0, 1)))
            blocks.append(rib)
    return trimesh.util.concatenate(blocks)


dome = [(0.022 * np.cos(a), 0.038 + 0.022 * np.sin(a)) for a in np.linspace(0, np.radians(70), 12)]
dome = [(0, 0.038)] + [p for p in dome if p[1] < 0.0595] + [(0.0075, 0.060), (0, 0.060)]
connector = trimesh.creation.cylinder(0.0055, 0.0105, sections=24)
connector.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, (1, 0, 0)))
connector.apply_translation((0, -0.03525, 0.0143))
post = trimesh.creation.box((0.030, 0.030, POST_M))
post.apply_translation((0, 0, -PLATE_M - POST_M / 2))
plate = trimesh.creation.box((0.110, 0.110, PLATE_M))
plate.apply_translation((0, 0, -PLATE_M / 2))

parts = [(rounded(0.065, 0.005, 0, 0.004), GREY), (rounded(0.060, 0.006, 0.004, 0.032), BLACK), (fins(), GREY),
         (turned([(0, 0.032), (0.0255, 0.032), (0.0255, 0.0395), (0, 0.0395)]), GREY), (turned(dome), GLASS),
         (connector, ALUMINIUM), (plate, ALUMINIUM), (post, ALUMINIUM)]
sensor = np.vstack([m.vertices for m, _ in parts[:6]])
print("sensor size mm", np.round(np.ptp(sensor, axis=0) * 1000, 1), " triangles", sum(len(m.faces) for m, _ in parts))
model = {"name": "Livox Mid-360", "source": "own drawing from the Livox Mid-360 user manual", "step": STEP_M,
         "body": [pack(m.triangles - [0, 0, ORIGIN_M], colour, STEP_M) for m, colour in parts]}
(Path(__file__).resolve().parent / "livox_mid360.json").write_text(json.dumps(model), encoding="utf-8")
