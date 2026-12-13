"""Decides where the crane bridge drives after the first look.

A crane scanner sees a ring, not a disc: too close below it a surface is under its steepest beam, too far away it meets
a flat roof at a shallow angle, and the points there are too thin to survive the outlier filter. While the bridge drives, the rings sweep over the hangar. The bridge goes just far enough for every part of
the object to lie in a ring at some moment, and stays where it is if that is already so.
"""
import numpy as np


def bridge_target(columns, tops, scanners, spec, start, cfg):
    """x where the bridge should end up. columns, tops: from FloorMap.roofs.
    scanners: estimated positions (K, 3) with the bridge at x = start, hanging upside down."""
    steepest = np.radians(spec["fov_deg"]["highest"] - 2)
    # Points per second and radian of elevation, all round: its beams spread evenly over both angles
    per_angle = cfg["point_rate_hz"] / (2 * np.pi * np.radians(spec["fov_deg"]["highest"] - spec["fov_deg"]["lowest"]))
    stops = np.arange(*cfg["reach_x_m"], 1.0)
    stops = np.append(stops[np.abs(stops - start) > 0.5], start)
    stops = stops[np.argsort(np.abs(stops - start), kind="stable")]      # nearest first
    seen = np.zeros((len(stops), len(columns)), bool)
    for scanner in scanners:
        away = np.hypot(scanner[0] + stops[:, None] - start - columns[:, 0], scanner[1] - columns[:, 1])
        drop = np.maximum(scanner[2] - tops, 0)
        distance = np.hypot(away, drop)
        on_roof = per_angle * drop / np.maximum(away * distance**2, 1e-6)   # points per second on 1 m2 of flat roof
        seen |= (away >= drop / np.tan(steepest)) & (distance <= spec["range_m"]["max"]) & (on_roof >= cfg["roof_points_m2_s"])
    # A drive also passes every nearer stop on the same side
    side = np.sign(np.round(stops - start, 6))
    share = np.array([seen[(side == 0) | ((side == s) & (np.abs(stops - start) <= abs(x - start)))].any(axis=0).mean()
                      for x, s in zip(stops, side)]) if len(columns) else np.zeros(len(stops))
    return float(stops[np.argmax(share >= share.max() - 0.01)])           # the nearest one that is as good as the best
