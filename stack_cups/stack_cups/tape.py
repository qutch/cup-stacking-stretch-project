"""Find the blue tape that marks the stacking area (roadmap 2.1). Pure numpy/OpenCV, no ROS,
so it is easy to test.

The stacking area is a rectangle outlined with blue tape on the table. From one color +
depth frame: the tape-coloured pixels (perception.tape_mask, the same colour that find_cup
uses to skip placed cups; the tape_* parameters), the depth points that land on them (moved
into base_link), only those at the tape's height, then the smallest rectangle around them
(cv2.minAreaRect). That gives the area's center and the direction of its edges, also when
part of the tape is hidden (e.g. by the cup in the gripper): the rectangle only needs the
tape's corners.
"""

import cv2
import numpy as np

from stack_cups import perception as P

MIN_POINTS = 50  # depth points on the tape needed for a measurement
PLANE_TOL = 0.02  # m: keep tape points this close to their most common height
PATCH_CELL = 0.03  # m: grid cell for joining blue points into patches
PATCH_BRIDGE = 0.15  # m: patches this close (each side of a gap) are one, e.g. the tape
# cut in two by the cup in the gripper
MIN_SIDE = 0.12  # m: a taped area's shorter side is at least this (else other blue)


def fold_direction(angle):
    """A direction (a line, so angle and angle + pi are the same) as an angle in
    [-pi/2, pi/2)."""
    return float((angle + np.pi / 2) % np.pi - np.pi / 2)


def rectangle_edges(corners):
    """For a rectangle's 4 corners (in order around it): the direction of the edge closest
    to the x axis (yaw, in [-pi/4, pi/4]), that edge's length and the other edge's length."""
    c = np.asarray(corners, dtype=float)
    e1, e2 = c[1] - c[0], c[2] - c[1]
    a1, a2 = (fold_direction(np.arctan2(e[1], e[0])) for e in (e1, e2))
    l1, l2 = float(np.linalg.norm(e1)), float(np.linalg.norm(e2))
    if abs(a1) <= abs(a2):
        return a1, l1, l2
    return a2, l2, l1


def tape_points(img, depth, K_color, K_depth, T_base, T_cd, step=2, colour=None):
    """Nx3 base_link points of the depth image that land on tape-coloured pixels of the
    color image, and the tape mask. T_base: (R, t) depth optical -> base_link; T_cd: depth
    optical -> color optical (the two cameras sit a little apart). colour: tape_mask's
    hue_min, hue_max, sat_min, val_min (default: perception.TAPE)."""
    mask = P.tape_mask(img, **(colour or {}))
    pts = P.backproject(depth, K_depth, step=step)
    if len(pts) == 0:
        return np.zeros((0, 3)), mask
    uv = np.round(P.project(P.to_base(pts, *T_cd), K_color)).astype(int)
    h, w = mask.shape[:2]
    inside = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    on_blue = np.zeros(len(pts), bool)
    on_blue[inside] = mask[uv[inside, 1], uv[inside, 0]] > 0
    return P.to_base(pts[on_blue], *T_base), mask


def tape_patch(pts, min_points=MIN_POINTS, flat_tol=PLANE_TOL, cell=PATCH_CELL,
               bridge=PATCH_BRIDGE):
    """The tape's points out of all tape-blue points: (points, height) or (None, why).

    The tape lies flat on the table, so keep the points within `flat_tol` of their most
    common height (upright blue things, people's dark clothes and the lab's walls, spread
    over many heights), join them into patches (in `cell`-sized steps, across gaps up to
    2 x `bridge`, so the tape stays one patch where the held cup hides part of it), and
    take the patch spread over the largest area. On the real robot a jacket behind the table made up
    30,000 of 31,000 blue pixels: around their median height, the "tape" was the jacket,
    and its center moved 15-77 cm from frame to frame."""
    levels, counts = np.unique(np.round(pts[:, 2] / 0.01), return_counts=True)
    z = float(levels[np.argmax(counts)] * 0.01)
    flat = pts[np.abs(pts[:, 2] - z) < flat_tol]
    if len(flat) < min_points:
        return None, f"only {len(flat)} blue points at one height ({z:.3f} m)"
    ij = np.floor((flat[:, :2] - flat[:, :2].min(axis=0)) / cell).astype(int)
    grid = np.zeros(ij.max(axis=0) + 1, np.uint8)
    grid[ij[:, 0], ij[:, 1]] = 1
    r = int(round(bridge / cell))
    grid = cv2.dilate(grid, np.ones((2 * r + 1, 2 * r + 1), np.uint8))
    n, labels = cv2.connectedComponents(grid, connectivity=8)
    patch = labels[ij[:, 0], ij[:, 1]]
    best, best_area = None, 0.0
    for k in range(1, n):
        p = flat[patch == k]
        if len(p) < min_points:
            continue
        area = cv2.contourArea(cv2.convexHull(p[:, :2].astype(np.float32)))
        if area > best_area:
            best, best_area = p, area
    if best is None:
        return None, f"no patch of {min_points} or more blue points at one height ({z:.3f} m)"
    return best, float(np.median(best[:, 2]))


def locate_tape(img, depth, K_color, K_depth, T_base, T_cd, step=2, min_points=MIN_POINTS,
                colour=None):
    """The taped area from one color + depth frame (colour: see tape_points).

    Returns a dict with img and mask, and when the tape was found: tape (the area's center
    in base_link; z = the tape's height), yaw (direction of the edge closest to base_link's
    x axis, in [-pi/4, pi/4]; turning the base by yaw makes it parallel to that edge),
    length (of that edge, m), width (of the other edge, m), corners (4x2 base_link xy) and
    n (points used). Otherwise "why" says what went wrong."""
    pts, mask = tape_points(img, depth, K_color, K_depth, T_base, T_cd, step, colour)
    out = {"img": img, "mask": mask}
    if len(pts) < min_points:
        out["why"] = (f"too little blue tape in view ({int(np.count_nonzero(mask))} blue pixels, "
                      f"{len(pts)} depth points on them)")
        return out
    pts, z = tape_patch(pts, min_points)
    if pts is None:
        out["why"] = z
        return out
    rect = cv2.minAreaRect(pts[:, :2].astype(np.float32))
    corners = cv2.boxPoints(rect).astype(float)
    yaw, length, width = rectangle_edges(corners)
    if min(length, width) < MIN_SIDE:
        out["why"] = (f"the biggest flat blue patch is {length:.2f} x {width:.2f} m: too "
                      f"small for the taped area")
        return out
    out.update(tape=np.array([rect[0][0], rect[0][1], z]), yaw=yaw, length=length,
               width=width, corners=corners, n=len(pts))
    return out
