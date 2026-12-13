"""Decides where the robots drive: next-best-view planning on the floor map.

The object's outline is split into 1 m columns. Every column should be seen from four sides (a "view": one column from
one side), because a surface is only scanned from the side it faces. Parts that hang above the floor need only two
opposite sides. Again and again, the robot that is free:
  1. updates the floor map with everything the robots and the mounted scanners have seen so far
  2. finds the shortest route to every reachable spot, and counts the new views each route would give
  3. drives the route with the most new views per second, and scans all the way: at transit speed far from the object,
     at scan speed near it
A robot stops when no route adds enough, or not enough for the time it takes. Other robots' routes are kept clear, so two robots never meet.

Only scanned points and estimated positions are used. `robot` is the real robot's command interface: wait() and go().
"""
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

from pipeline.floor_map import Routes
from pipeline.merge import has_neighbours, near_limit, object_returns, place_moving
from pipeline.robot_localize import at, refine_path

SIDES = 4
SPOT_M = 2.0      # one candidate spot in each square this wide
FIRST_LOOK = 12   # this many promising spots get their full route checked


def visible(floor, columns, lowest, spots, height, cfg):
    """Which views each spot gives: (spot index, view index) pairs, view = column * SIDES + side."""
    steep = np.tan(np.radians(cfg["steepest_view_deg"]))
    nearest = np.maximum(0, lowest - height) / steep          # closer than this, the part is above the lidar's view
    offset = spots[:, None] - columns[None]
    distance = np.hypot(offset[..., 0], offset[..., 1])
    spot, column = np.nonzero((distance >= nearest) & (distance <= np.maximum(cfg["view_range_m"], nearest + 4)))
    if len(spot) == 0:
        return spot, column
    # Line of sight at robot height, ending 1 m before the column so that it does not hide itself
    length = distance[spot, column]
    end = np.clip(1 - 1.0 / np.maximum(length, 1e-6), 0, 1)[:, None] * np.linspace(0, 1, 40)
    line = spots[spot][:, None] - end[..., None] * offset[spot, column][:, None]
    clear = ~floor.blocked[floor.cells(line.reshape(-1, 2))].reshape(len(spot), -1).any(axis=1)
    spot, column = spot[clear], column[clear]
    side = np.floor(np.arctan2(*offset[spot, column].T[::-1]) / (2 * np.pi) * SIDES + 0.5).astype(int) % SIDES
    return spot, column * SIDES + side


def roomiest(free, size):
    """One cell per size x size block: the free one farthest from anything else. So narrow lanes get a spot too."""
    room = distance_transform_edt(free)
    blocks = room.reshape(room.shape[0] // size, size, room.shape[1] // size, size).transpose(0, 2, 1, 3).reshape(-1, size * size)
    best = blocks.argmax(axis=1)[blocks.max(axis=1) > 0]
    row, column = np.divmod(np.flatnonzero(blocks.max(axis=1) > 0), room.shape[1] // size)
    return row * size + best // size, column * size + best % size


def along(start, waypoints, spacing=1.0):
    """Positions every `spacing` metres along a route."""
    corners = np.vstack([start[:2], waypoints])
    pieces = [a + np.linspace(0, 1, max(2, int(np.hypot(*(b - a)) / spacing) + 1))[:, None] * (b - a)
              for a, b in zip(corners[:-1], corners[1:])]
    return np.vstack(pieces)


class Crew:
    """All robots and the shared floor map."""

    def __init__(self, robots, starts, floor, hangar, inside, ground, spec, system):
        self.floor, self.hangar, self.inside, self.ground, self.spec = floor, hangar, inside, ground, spec
        self.cfg, self.merge, self.match = system["planner"], system["merge"], system["robot_localization"]
        self.height = ground["lidar"]["height_m"]
        battery, rate = ground["battery"], ground["turn_rate_rad_s"]
        # What a waypoint costs on top of its metres: an average turn of 45 degrees, plus stopping and starting again
        self.corner_s = (np.pi / 4 / rate + rate / ground["turn_acceleration_rad_s2"]
                         + ground["scan_speed_m_s"] / ground["acceleration_m_s2"])
        self.time_limit = min(self.cfg["max_time_s"], battery["runtime_h"] * 3600 * (1 - battery["keep_share"]))
        self.robots = [{"robot": r, "pose": np.array(s, float), "clock": 0.0, "recorded": 0.0, "legs": [], "route": None,
                        "plan": [np.array(s[:2], float)], "data": []} for r, s in zip(robots, starts)]
        self.seen = np.zeros((*floor.columns.shape[:2], SIDES), bool)
        self.pending = []    # (time, function): what a robot learns on a leg counts only once that leg is over

    def record(self, unit, readings, error):
        """Work out where the robot drove on this leg, and queue what it saw for the shared map."""
        local, seconds, rolled = readings
        path, _ = refine_path(self.inside, local, seconds, rolled, unit["pose"], error, self.ground["odometry_error"],
                              self.height, self.match)
        unit["data"].append((local, seconds + unit["recorded"], rolled, path + [unit["recorded"], 0, 0, 0]))
        world = place_moving(local, seconds, path, self.height)
        keep = object_returns(self.hangar, world, seconds + unit["recorded"], np.linalg.norm(local, axis=1), self.spec,
                              near_limit(path, seconds, self.merge), self.merge)
        found = world[keep]
        if len(found):   # random outliers bunch up around a standing robot and would look like an object
            found = found[has_neighbours(found, self.merge["outlier_min_neighbours"], self.merge["outlier_radius_m"])]
        unit["pose"] = path[-1, 1:]
        unit["recorded"] += float(rolled[-1, 0])
        unit["clock"] = unit["recorded"]

        def learn():
            self.floor.add_object(found, robot=True)
            times = np.arange(0.5, max(0.6, seconds[-1]), 1.0)
            for t, spot in zip(times, at(path, times)):
                self.floor.look(spot[:2], world[(seconds >= t - 0.5) & (seconds < t + 0.5)])
        self.pending.append((unit["clock"], learn))

    def views(self, spots):
        columns, lowest, _ = self.floor.object_columns()
        spot, view = visible(self.floor, columns, lowest, spots, self.height, self.cfg)
        cell = self.floor.cells(columns, 1.0, self.seen.shape[:2])
        fresh = ~self.seen[cell[0][view // SIDES], cell[1][view // SIDES], view % SIDES]
        return spot[fresh], view[fresh], cell

    def mark(self, spots):
        """Counts the views these spots give as done. A hanging part (belly, wing) is open below, so one look shows most
        of it: that also counts for the two neighbouring sides, and only the opposite side is still wanted."""
        _, view, cell = self.views(spots)
        column, side = view // SIDES, view % SIDES
        self.seen[cell[0][column], cell[1][column], side] = True
        hanging = self.floor.object_columns()[1][column] >= self.cfg["hanging_m"]
        for turn in (1, -1):
            self.seen[cell[0][column[hanging]], cell[1][column[hanging]], (side[hanging] + turn) % SIDES] = True

    def speed_limit(self):
        """Function: places (N, 2) -> speed limit there (N,), slow near everything known of the object at this moment."""
        columns = self.floor.object_columns()[0]
        slow, fast = self.ground["scan_speed_m_s"], self.ground["transit_speed_m_s"]
        if len(columns) == 0:
            return lambda places: np.full(len(places), fast)
        tree = cKDTree(columns)
        return lambda places: np.where(tree.query(places)[0] <= self.ground["scan_within_m"], slow, fast)

    def best_route(self, unit):
        """Waypoints of the route with the most new views per second, or None."""
        others = [u for u in self.robots if u is not unit]
        keep_out = [p for u in others for p in (along(u["route"][0], u["route"][1], 0.5) if u["route"] and u["clock"] > unit["clock"]
                                                else [u["pose"][:2]])]
        ok = self.floor.passable(unit["pose"], keep_out)
        routes = Routes(self.floor, ok, unit["pose"])
        spots = self.floor.centres[roomiest(np.isfinite(routes.metres), round(SPOT_M / self.floor.cell))]
        if len(spots) == 0:
            return None
        metres = routes.metres[self.floor.cells(spots)]
        spot, view, _ = self.views(spots)
        speed_at = self.speed_limit()
        seconds = metres / speed_at(unit["pose"][None, :2]) + 2 * self.corner_s + self.cfg["replan_time_s"]
        promise = np.bincount(spot, minlength=len(spots)) / seconds
        views = len(self.floor.object_columns()[0]) * SIDES
        enough = self.cfg["min_gain"] * views
        worth = self.cfg["min_gain_per_s"] * views if unit["route"] else 0   # the first drive is long for every object
        best = (0.0, None)
        for i in np.argsort(-promise)[:FIRST_LOOK]:
            if promise[i] == 0 or metres[i] < 0.5:
                continue
            waypoints = routes.to(spots[i])
            passed = along(unit["pose"], waypoints, 2.0)
            gain = len(np.unique(self.views(passed)[1]))
            steps = np.hypot(*np.diff(passed, axis=0).T)
            rate = gain / ((steps / speed_at((passed[1:] + passed[:-1]) / 2)).sum() + self.corner_s * len(waypoints) + self.cfg["replan_time_s"])
            if gain >= enough and rate >= worth and rate > best[0]:
                best = (rate, waypoints)
        return self.approach(unit, routes, spots) if best[1] is None else best[1]

    def approach(self, unit, routes, spots):
        """Nothing new in sight, but most of the object unseen and far away: drive as near as checked floor allows and
        look from there. Happens when a belt of unchecked floor lies between the robot and the object."""
        columns, *_ = self.floor.object_columns()
        if len(columns) == 0 or self.seen[self.floor.cells(columns, 1.0, self.seen.shape[:2])].mean() > 0.5:
            return None
        gap = lambda places: np.linalg.norm(places[:, None] - columns[None], axis=2).min(axis=1)
        here, there = gap(unit["pose"][None, :2])[0], gap(spots)
        if here < self.cfg["view_range_m"] or here - there.min() < 3:
            return None
        return routes.to(spots[there.argmin()])

    def explore(self, first_look_s, parked, progress=lambda seconds: None):
        """Run the whole mission. first_look_s: how long the fixed scanners record; robots scan too while they wait."""
        after = {"position_m": 0.03, "angle_deg": 0.2}       # how well a pose is known after the first correction
        for unit in self.robots:
            self.record(unit, unit["robot"].wait(first_look_s + self.cfg["plan_time_s"]), parked)
        idle = 0
        while idle < len(self.robots):
            unit = min(self.robots, key=lambda u: u["clock"])
            now = unit["clock"]
            for moment, learn in [p for p in self.pending if p[0] <= now]:
                learn()
            self.pending = [p for p in self.pending if p[0] > now]
            waypoints = self.best_route(unit) if now < self.time_limit else None
            if waypoints is None:                             # nothing worth driving to: look again after the others' legs
                idle += 1
                unit["clock"] = max([now] + [u["clock"] for u in self.robots]) + 1e-3 * idle
                continue
            idle = 0
            pause = now - unit["recorded"] + self.cfg["replan_time_s"]
            self.record(unit, unit["robot"].wait(pause), after)
            start = unit["pose"].copy()
            self.mark(along(start, waypoints, 2.0))           # reserve these views, so the other robot looks elsewhere
            unit["plan"] += list(waypoints)
            self.record(unit, unit["robot"].go(waypoints, start, self.speed_limit()), after)
            unit["route"] = (start, waypoints)
            progress(unit["clock"])
