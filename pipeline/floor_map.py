"""Top-down map of the hangar floor: where a robot may drive, and where the object is.

Built only from the hangar STL and scanned points. Each cell of the floor grid is
  - blocked: the hangar, or enough object points, at a height the robot would hit
  - known free: a fixed scanner saw bare floor and nothing hangs above, or a robot's own lidar looked across it
  - unknown: everything else. Robots keep out until someone has checked it.
"""
import numpy as np
from scipy.ndimage import binary_closing, binary_dilation, binary_fill_holes, distance_transform_edt
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

HALF_X, HALF_Y, ROOF = 40.0, 36.0, 31    # clear floor and height of the hangar, metres
COLUMN_M = 1.0                           # grid for the object's outline and lowest height
BEARINGS = 720                           # a look around is split into half-degree slices


class FloorMap:
    def __init__(self, hangar, cfg):
        self.cfg, self.cell = cfg, cfg["cell_m"]
        self.shape = (round(2 * HALF_X / self.cell), round(2 * HALF_Y / self.cell))
        index = np.stack(np.meshgrid(*map(np.arange, self.shape), indexing="ij"), axis=-1)
        self.centres = (index + 0.5) * self.cell - [HALF_X, HALF_Y]
        low, high = cfg["band_m"]
        levels = [np.dstack([self.centres, np.full(self.shape, z)]).reshape(-1, 3) for z in np.arange(low + 0.05, high, 0.15)]
        # Half a cell's diagonal catches every wall that crosses a cell, and stays below the 0.2 m down to the floor
        self.hangar = np.any([hangar.distance(level) < self.cell * 0.71 for level in levels], axis=0).reshape(self.shape)
        self.hits = np.zeros(self.shape, int)          # object returns at robot height
        self.floor = np.zeros(self.shape, int)         # bare floor returns from the fixed scanners
        self.looked = np.zeros(self.shape, bool)       # checked free by a robot's own lidar
        self.columns = np.zeros((round(2 * HALF_X / COLUMN_M), round(2 * HALF_Y / COLUMN_M), ROOF))   # object returns per m3

    def cells(self, xy, size=None, shape=None):
        shape = shape or self.shape
        ij = np.floor((np.asarray(xy) + [HALF_X, HALF_Y]) / (size or self.cell)).astype(int)
        return tuple(np.clip(ij, 0, np.array(shape) - 1).T)

    def add_object(self, points, robot=False):
        """robot: these are returns of a driving robot. Their places are less exact, so each counts less as proof of an
        object. But they come from close by with little noise, so they show lower obstacles than the far wall scanners."""
        low, high = self.cfg["band_m"]
        low, weight = (self.cfg["robot_low_m"], self.cfg["robot_hit_weight"]) if robot else (low, 1.0)
        in_way = points[(points[:, 2] > low) & (points[:, 2] < high)]
        np.add.at(self.hits, self.cells(in_way[:, :2]), 1)
        height = np.clip(points[:, 2].astype(int), 0, ROOF - 1)
        np.add.at(self.columns, (*self.cells(points[:, :2], COLUMN_M, self.columns.shape[:2]), height), weight)

    def add_floor(self, points):
        """Returns of a fixed scanner that lie on the floor."""
        np.add.at(self.floor, self.cells(points[np.abs(points[:, 2]) < 0.1][:, :2]), 1)

    def look(self, position, points):
        """One second of robot lidar from (nearly) one position: floor is free up to the first thing at robot height."""
        low, high = self.cfg["band_m"]
        offset = points[:, :2] - position
        distance = np.hypot(*offset.T)
        bearing = self._bearing(offset)
        level = (points[:, 2] < high) & (distance > 0.7)   # beams that run low enough to notice an obstacle
        reach = np.where(np.bincount(bearing[level], minlength=BEARINGS) >= 3, self.cfg["look_range_m"], 0.0)
        hit = level & (points[:, 2] > low)
        np.minimum.at(reach, bearing[hit], distance[hit])
        offset = self.centres - position
        self.looked |= np.hypot(offset[..., 0], offset[..., 1]) < reach[self._bearing(offset)] - self.cell

    @staticmethod
    def _bearing(offset):
        angle = np.arctan2(offset[..., 1], offset[..., 0])
        return ((angle + np.pi) / (2 * np.pi) * BEARINGS).astype(int) % BEARINGS

    @property
    def blocked(self):
        return self.hangar | (self.hits >= self.cfg["min_hits"])

    def object_columns(self):
        """(centres (N, 2), lowest height (N,), top height (N,)) of the 1 m columns that hold object points."""
        solid = self.columns >= self.cfg["min_hits_m3"]
        i, j = np.nonzero(solid.any(axis=2))
        return ((np.column_stack([i, j]) + 0.5) * COLUMN_M - [HALF_X, HALF_Y], solid[i, j].argmax(axis=1).astype(float),
                ROOF - solid[i, j, ::-1].argmax(axis=1).astype(float))

    def roofs(self):
        """(centres (N, 2), top height (N,)) of every column inside the object's outline. A flat roof that no scanner has
        seen yet leaves a hole in the map: it counts too, as high as the object's highest point."""
        columns, _, tops = self.object_columns()
        height = np.zeros(self.columns.shape[:2])
        height[self.cells(columns, COLUMN_M, height.shape)] = tops
        known = height > 0
        hole = binary_fill_holes(binary_closing(np.pad(known, 2), np.ones((3, 3))))[2:-2, 2:-2] & ~known
        height[hole] = height.max()
        i, j = np.nonzero(height)
        return (np.column_stack([i, j]) + 0.5) * COLUMN_M - [HALF_X, HALF_Y], height[i, j]

    def tall_object_between(self, x_from, x_to, above):
        """True if object points reach higher than `above` anywhere between two places along the hangar."""
        first, last = (np.clip(int(np.floor(x + HALF_X)), 0, self.columns.shape[0] - 1) for x in sorted((x_from, x_to)))
        return bool((self.columns[first:last + 1, :, int(above):] >= self.cfg["min_hits_m3"]).any())

    def passable(self, here, keep_out):
        """Cells where the robot's centre may be. here: its position. keep_out: positions of other robots and their routes."""
        overhead = binary_dilation((self.columns >= self.cfg["min_hits_m3"]).any(axis=2), iterations=1)
        bare = (self.floor > 0) & ~np.kron(overhead, np.ones((round(COLUMN_M / self.cell),) * 2, bool))
        own = np.hypot(*(self.centres - here[:2]).transpose(2, 0, 1)) < 0.8   # the robot stands here, so it is free
        blocked = self.blocked
        unknown = ~(self.looked | bare | blocked | own)
        ok = (distance_transform_edt(~blocked) * self.cell > self.cfg["obstacle_margin_m"]) \
            & (distance_transform_edt(~unknown) * self.cell > self.cfg["unknown_margin_m"])
        for spot in keep_out:
            ok &= np.hypot(*(self.centres - spot).transpose(2, 0, 1)) > self.cfg["robot_margin_m"]
        ok[self.cells(here[None, :2])] = True
        return ok


def clear_line(ok, floor, a, b):
    """True if the straight line from a to b stays on passable cells."""
    steps = max(2, int(np.hypot(*(b - a)) / 0.1))
    return ok[floor.cells(a + np.linspace(0, 1, steps)[:, None] * (b - a))].all()


class Routes:
    """Shortest routes from one position to every passable cell (Dijkstra's algorithm on the floor grid)."""

    def __init__(self, floor, ok, here):
        self.floor, self.ok, self.here = floor, ok, np.asarray(here[:2], float)
        number = np.arange(ok.size).reshape(ok.shape)
        starts, ends, lengths = [], [], []
        for di, dj in ((1, 0), (0, 1), (1, 1), (1, -1)):
            a = (slice(0, ok.shape[0] - di), slice(max(0, -dj), ok.shape[1] - max(0, dj)))
            b = (slice(di, ok.shape[0]), slice(max(0, dj), ok.shape[1] + min(0, dj)))
            both = ok[a] & ok[b]
            starts.append(number[a][both])
            ends.append(number[b][both])
            lengths.append(np.full(both.sum(), np.hypot(di, dj) * floor.cell))
        graph = coo_matrix((np.concatenate(lengths), (np.concatenate(starts), np.concatenate(ends))), shape=(ok.size,) * 2).tocsr()
        source = number[floor.cells(self.here[None])][0]
        self.metres, self.previous = dijkstra(graph, directed=False, indices=source, return_predecessors=True)
        self.metres = self.metres.reshape(ok.shape)

    def to(self, target):
        """Waypoints (K, 2) from here to the target position, with needless corners removed."""
        node, cells = np.ravel_multi_index(self.floor.cells(np.asarray(target)[None]), self.ok.shape)[0], []
        while node >= 0:
            cells.append(node)
            node = self.previous[node]
        path = np.vstack([self.here, self.floor.centres.reshape(-1, 2)[cells[::-1]][1:]])
        corners, i = [], 0
        while i < len(path) - 1:
            j = len(path) - 1
            while j > i + 1 and not clear_line(self.ok, self.floor, path[i], path[j]):
                j -= 1
            corners.append(path[j])
            i = j
        return np.array(corners).reshape(-1, 2)
