"""Binary little-endian PLY read/write for point clouds (vertex element only).

Shared by every side: the pipeline writes the output cloud, sim writes debug clouds, eval reads.
"""
import numpy as np

PLY_TYPES = {"float": "<f4", "double": "<f8", "uchar": "u1", "int": "<i4", "uint": "<u4"}


def read_ply(path):
    """Returns a numpy structured array with one field per vertex property."""
    with open(path, "rb") as f:
        fields, count = [], 0
        while (line := f.readline().strip()) != b"end_header":
            parts = line.decode().split()
            if parts[:2] == ["element", "vertex"]:
                count = int(parts[2])
            elif parts[0] == "property":
                fields.append((parts[2], PLY_TYPES[parts[1]]))
        return np.fromfile(f, dtype=fields, count=count)


def write_ply(path, xyz, sensor, comment=""):
    """xyz: (N, 3) floats in the hangar world frame. sensor: (N,) ints 0..255, one id per sensor unit."""
    data = np.empty(len(xyz), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("sensor", "u1")])
    data["x"], data["y"], data["z"] = np.asarray(xyz, dtype=np.float32).T
    data["sensor"] = sensor
    header = (f"ply\nformat binary_little_endian 1.0\ncomment {comment}\nelement vertex {len(data)}\n"
              "property float x\nproperty float y\nproperty float z\nproperty uchar sensor\nend_header\n")
    with open(path, "wb") as f:
        f.write(header.encode())
        data.tofile(f)
