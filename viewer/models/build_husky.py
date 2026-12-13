"""One-time tool: turn Clearpath's official Husky A300 model into the small file the replay shows.

python -m pip install pycollada
python viewer/models/build_husky.py   ->   viewer/models/husky_a300.json

Downloads the meshes named in the robot's URDF (its official shape + joint description), places each part
with the URDF's joint offsets, and reduces the triangle count for the browser. Licence: husky_a300.LICENSE
"""
import base64
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import open3d as o3d
import trimesh

HERE = Path(__file__).resolve().parent
SOURCE = "https://raw.githubusercontent.com/clearpathrobotics/clearpath_common/3ef850050f5b55a4b6672e94fee2fa372be74405/"
MESHES = SOURCE + "clearpath_platform_description/meshes/a300/"
STEP_M = 0.0005                                       # vertices are stored as 16-bit steps of 0.5 mm
DARK, METAL = (0.10, 0.10, 0.11), (0.45, 0.46, 0.48)  # STL files carry no colour

# From a300.urdf.xacro and the files it includes, metres, relative to the chassis link. Right side = mirrored.
BEAM = np.array([0, 0.192 + 0.0159, 0.03763])         # suspension mount + spacer
SPACER = np.array([0, 0.192, 0.03763])
AXLE = BEAM + [0.256, 0.0095, -0.0085]                # motor position; rear = -x
WHEEL_OUT = 0.0655                                    # wheel centre sits this far outside the motor
WHEEL_RADIUS = 0.1651


def parts(name, folder):
    """(triangles (N, 3, 3), colour) for every material in a mesh file."""
    path = Path(folder) / Path(name).name
    if not path.exists():
        urllib.request.urlretrieve(MESHES + name, path)
    if name.endswith(".stl"):
        return [(trimesh.load(path).triangles, None)]
    scene = trimesh.load(path, force="scene")
    return [(m.triangles, m.visual.material.main_color[:3] / 255) for m in scene.dump()]


def simplify(triangles, target):
    if len(triangles) <= target:
        return triangles
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(np.array(triangles).reshape(-1, 3)),
                                     o3d.utility.Vector3iVector(np.arange(len(triangles) * 3).reshape(-1, 3)))
    mesh = mesh.remove_duplicated_vertices().simplify_quadric_decimation(target)
    return np.asarray(mesh.vertices)[np.asarray(mesh.triangles)]


def place(triangles, offset=(0, 0, 0), half_turn=False):
    return triangles * ([-1, -1, 1] if half_turn else [1, 1, 1]) + np.asarray(offset)


def pack(triangles, colour, step=STEP_M):
    steps = np.round(triangles / step).astype("<i2")
    return {"colour": [round(float(c), 3) for c in colour], "triangles": base64.b64encode(steps.tobytes()).decode()}


def main(folder):
    Path(folder).mkdir(parents=True, exist_ok=True)
    body = []
    for name, target, half_turns in [("chassis.dae", 9000, [False]), ("livery.dae", 2500, [False]), ("status_lights.dae", 400, [False]),
                                     ("attachments/bumper.dae", 1200, [False, True]), ("attachments/top_plate.dae", 600, [False])]:
        found = parts(name, folder)
        total = sum(len(t) for t, _ in found)
        for triangles, colour in found:
            small = simplify(triangles, max(60, int(target * len(triangles) / total)))
            body += [pack(place(small, half_turn=turn), colour) for turn in half_turns]
    spacer, beam, motor = (simplify(parts(f"drivetrain/{n}.stl", folder)[0][0], t)
                           for n, t in [("suspension_spacer", 200), ("suspension_beam", 800), ("motor", 900)])
    wheels, shapes = [], {}
    for side in (1, -1):                              # 1 = left (+y), -1 = right
        name, mirror = "left" if side > 0 else "right", np.array([1, side, 1])
        body += [pack(place(spacer, SPACER * mirror, side < 0), METAL), pack(place(beam, BEAM * mirror, side < 0), DARK)]
        wheel = simplify(parts(f"drivetrain/wheels/outdoor_{name}.stl", folder)[0][0], 4000)
        shapes[name] = pack(place(wheel, half_turn=side < 0), DARK)
        for front in (1, -1):
            axle = AXLE * mirror * [front, 1, 1]
            body.append(pack(place(motor, axle, side > 0), METAL))
            wheels.append({"side": name, "position": (axle + [0, side * WHEEL_OUT, 0]).round(5).tolist()})
    model = {"name": "Clearpath Husky A300", "source": MESHES, "step": STEP_M, "wheel_radius": WHEEL_RADIUS,
             "chassis_height": round(WHEEL_RADIUS - AXLE[2], 5), "body": body, "wheel_shapes": shapes, "wheels": wheels}
    (HERE / "husky_a300.json").write_text(json.dumps(model), encoding="utf-8")
    urllib.request.urlretrieve(SOURCE + "LICENSE", HERE / "husky_a300.LICENSE")
    count = lambda p: len(base64.b64decode(p["triangles"])) // 18
    print(f"{sum(map(count, body)) + 2 * sum(map(count, shapes.values())):,} triangles, "
          f"{(HERE / 'husky_a300.json').stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "out/husky_source")
