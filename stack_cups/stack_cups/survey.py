"""Where the loose cups are, from one look around before the first cup (no ROS).

stack_pyramid's survey looks once from where the robot starts, with find_cup's SEARCH head
poses, and keeps every loose red cup it sees in odom. Each find_cup then drives straight
to the remembered cup nearest the robot and locks onto it there, instead of looking and
searching from the tape again for every cup (on the robot each search took up to nine
head poses and drives in 0.4 m steps, and a cup at the table's far end was missed).

A remembered spot is only a hint: find_cup measures the cup again from beside it, and if
no loose cup is there it looks and searches as before.
"""

import numpy as np


def merge_sightings(points, radius=0.07, min_seen=2):
    """Group xy sightings (one per cup per frame, odom) into cups. Each sighting joins the
    first group whose center (the median of its sightings) is within `radius`, else it
    starts a group. Returns [(xy, count)] of the groups seen at least `min_seen` times,
    most seen first. Two cups stand at least a rim diameter (~9.5 cm) apart, so `radius`
    under that keeps them apart, while one cup seen from several head poses is one group."""
    groups = []  # [list of xy]
    for p in points:
        p = np.asarray(p, dtype=float)[:2]
        for g in groups:
            if np.linalg.norm(np.median(g, axis=0) - p) <= radius:
                g.append(p)
                break
        else:
            groups.append([p])
    cups = [(np.median(g, axis=0), len(g)) for g in groups if len(g) >= min_seen]
    cups.sort(key=lambda c: -c[1])
    return cups


def next_cup(cups, xy):
    """The remembered cup (odom xy) nearest `xy` (the base's position), or None."""
    if not cups:
        return None
    xy = np.asarray(xy, dtype=float)[:2]
    return min(cups, key=lambda c: float(np.linalg.norm(np.asarray(c) - xy)))


def forget(cups, xy, radius=0.15):
    """`cups` without those within `radius` of `xy` (a cup just picked up)."""
    if xy is None:
        return list(cups)
    xy = np.asarray(xy, dtype=float)[:2]
    return [c for c in cups if np.linalg.norm(np.asarray(c, dtype=float) - xy) > radius]
