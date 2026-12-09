"""Find the blue tape that marks the stacking area (roadmap 2.1). Pure numpy/OpenCV, no ROS,
so it is easy to test.

The stacking area is a rectangle outlined with blue tape on the table. From one color +
depth frame (locate_tape):
  1. the tape-coloured pixels (perception.tape_mask, the same colour that find_cup uses
     to skip placed cups; the tape_* parameters), as blobs in the image;
  2. the depth points that land on them (moved into base_link) give the table's height
     (refined from the table around them), and keep only the blobs whose depth points
     mostly lie at it: the tape is flat on the table, people, stools and windows are not;
  3. every pixel of those blobs is moved onto that plane along its camera ray (plane_points);
  4. the points join into patches, the one that best fits the tape (its size if known,
     else the widest) is the tape, and the smallest rectangle around it
     (cv2.minAreaRect) gives the area's center, size and the direction of its edges, also
     when part of the tape is hidden (e.g. by the cup in the gripper).
Step 3 is what makes it steady: on the robot only ~1,000 of the ~34,000 tape pixels in a
frame had a depth point of their own (thin tape, far and at a low angle), and patches
built from those were 0.51-0.93 m long frame to frame; from the plane, 6 of 6 frames
agreed within 2 mm and 0.1 deg.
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
# A part of the blue points (before bridging) narrower than LINE_WIDTH and at least
# LINE_LENGTH long is a line, not tape: the table's edge banding on stretch-re2-2204 passes
# the tape colour, 0.009-0.010 m wide and 0.3-0.37 m long, 12 cm from the tape at its
# height, and bridged into it made a 0.81 x 0.33 m "tape" over a loose cup. A strip of tape
# is 0.025 m (sim) to ~0.05 m (robot) wide.
LINE_WIDTH = 0.015
LINE_LENGTH = 0.10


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


def drop_lines(pts, cell=PATCH_CELL, width=LINE_WIDTH, length=LINE_LENGTH):
    """`pts` (Nx3) without the parts (joined in `cell`-sized steps, no bridging) that are
    thin lines: narrower than `width` and at least `length` long (see LINE_WIDTH)."""
    if len(pts) == 0:
        return pts
    ij = np.floor((pts[:, :2] - pts[:, :2].min(axis=0)) / cell).astype(int)
    grid = np.zeros(ij.max(axis=0) + 1, np.uint8)
    grid[ij[:, 0], ij[:, 1]] = 1
    n, labels = cv2.connectedComponents(grid, connectivity=8)
    part = labels[ij[:, 0], ij[:, 1]]
    keep = np.ones(len(pts), bool)
    for k in range(1, n):
        sel = part == k
        if sel.sum() < 3:
            continue
        _, (w, h), _ = cv2.minAreaRect(pts[sel, :2].astype(np.float32))
        if min(w, h) < width and max(w, h) >= length:
            keep[sel] = False
    return pts[keep]


def tape_patch(pts, min_points=MIN_POINTS, flat_tol=PLANE_TOL, cell=PATCH_CELL,
               bridge=PATCH_BRIDGE):
    """The tape's points out of all tape-blue points: (points, height) or (None, why).

    The tape lies flat on the table, so keep the points within `flat_tol` of their most
    common height (upright blue things, people's dark clothes and the lab's walls, spread
    over many heights), join them into patches (in `cell`-sized steps, across gaps up to
    2 x `bridge`, so the tape stays one patch where the held cup hides part of it), and
    take the patch spread over the largest area. On the real robot a jacket behind the table made up
    30,000 of 31,000 blue pixels: around their median height, the "tape" was the jacket,
    and its center moved 15-77 cm from frame to frame. Thin lines (see LINE_WIDTH) are
    left out before bridging."""
    levels, counts = np.unique(np.round(pts[:, 2] / 0.01), return_counts=True)
    z = float(levels[np.argmax(counts)] * 0.01)
    flat = pts[np.abs(pts[:, 2] - z) < flat_tol]
    flat = drop_lines(flat, cell)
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


def _sides(found, length, width):
    return (sorted((float(found["length"]), float(found["width"]))),
            sorted((float(length), float(width))))


def oversize(found, length, width, tol):
    """Whether `found` (a locate_tape result with the tape) has a side more than `tol`
    longer than the tape's (`length` x `width`, either order): it is the tape with other
    blue joined to it. length or width 0 = no check (False)."""
    if length <= 0.0 or width <= 0.0:
        return False
    seen, want = _sides(found, length, width)
    return any(s > w + tol for s, w in zip(seen, want))


def size_mismatch(found, length, width, tol):
    """Why `found` (a locate_tape result with the tape) is not the whole taped area, or
    None if its sides are each within `tol` of `length` x `width` (in either order).
    length or width 0 = no check. A view of only part of the tape (at the edge of the
    image, or far along the table) fits a rectangle of the wrong size, and its direction
    can be far off: on the robot, from 1.24 m away, readings of -9.2 and +9.9 deg turned
    the base until only one side of the tape was in view (0.49 x 0.03 m). Too big a
    rectangle (0.82 x 0.29 m) is the tape with other blue joined to it."""
    if length <= 0.0 or width <= 0.0:
        return None
    seen, want = _sides(found, length, width)
    if all(abs(s - w) <= tol for s, w in zip(seen, want)):
        return None
    why = ("other blue is joined to it" if oversize(found, length, width, tol)
           else "only part of it is in view")
    return (f"the tape looks {found['length']:.2f} x {found['width']:.2f} m, not "
            f"{want[1]:.2f} x {want[0]:.2f} m (+/- {tol:.2f}): {why}")


AGREE = 0.6  # a blob is on the table if this share of its depth points is at its height
MIN_CHECK = 10  # depth points a blob needs to be checked (fewer: left out)
MAX_RAY = 3.0  # m: pixels whose ray meets the table farther than this are left out


def color_to_base(T_base, T_cd):
    """(R, t) color optical -> base_link, from depth optical -> base_link and depth
    optical -> color optical."""
    (Rb, tb), (Rcd, tcd) = T_base, T_cd
    R = np.asarray(Rb, float) @ np.asarray(Rcd, float).T
    return R, np.asarray(tb, float) - R @ np.asarray(tcd, float)


def plane_points(img, depth, K_color, K_depth, T_base, T_cd, step=2, colour=None,
                 flat_tol=PLANE_TOL):
    """The tape's pixels moved onto the table plane (see the module doc, steps 1-3):
    (Nx3 base_link points or None, table height or why, mask)."""
    mask = P.tape_mask(img, **(colour or {}))
    h, w = mask.shape[:2]
    pts = P.backproject(depth, K_depth, step=step)
    if len(pts) == 0:
        return None, "no depth points", mask
    uv = np.round(P.project(P.to_base(pts, *T_cd), K_color)).astype(int)
    inside = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    pts, uv = P.to_base(pts[inside], *T_base), uv[inside]
    on_blue = mask[uv[:, 1], uv[:, 0]] > 0
    blue, uvb = pts[on_blue], uv[on_blue]
    if len(blue) < MIN_CHECK:
        return None, (f"too little blue tape in view ({int(np.count_nonzero(mask))} blue "
                      f"pixels, {len(blue)} depth points on them)"), mask
    levels, counts = np.unique(np.round(blue[:, 2] / 0.01), return_counts=True)
    z = float(levels[np.argmax(counts)] * 0.01)
    # the blobs whose depth points mostly lie at that height
    n, labels = cv2.connectedComponents((mask > 0).astype(np.uint8), connectivity=8)
    blob = labels[uvb[:, 1], uvb[:, 0]]
    flat = np.abs(blue[:, 2] - z) < flat_tol
    total = np.bincount(blob, minlength=n)
    level = np.bincount(blob, weights=flat, minlength=n)
    keep = (total >= MIN_CHECK) & (level >= AGREE * np.maximum(total, 1))
    keep[0] = False
    on_table = keep[labels]
    if not on_table.any():
        return None, f"no blue blob lies flat on the table (at {z:.3f} m)", mask
    # the table's height from the table around those blobs (not the tape: its own depth
    # is the noisiest), if there is enough of it
    near = cv2.dilate(on_table.astype(np.uint8), np.ones((31, 31), np.uint8)) > 0
    around = near[uv[:, 1], uv[:, 0]] & ~on_blue & (np.abs(pts[:, 2] - z) < 0.05)
    if np.count_nonzero(around) >= MIN_POINTS:
        z = float(np.median(pts[around, 2]))
    vs, us = np.nonzero(on_table[::step, ::step])
    vs, us = vs * step, us * step
    K = np.asarray(K_color, float).reshape(3, 3)
    rays = np.stack([(us - K[0, 2]) / K[0, 0], (vs - K[1, 2]) / K[1, 1], np.ones(len(us))],
                    axis=1)
    R, t = color_to_base(T_base, T_cd)
    d = rays @ R.T
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (z - t[2]) / d[:, 2]
    good = (s > 0) & (s * np.linalg.norm(d, axis=1) < MAX_RAY)
    return t + s[good, None] * d[good], z, mask


def pick_patch(pts, size=None, min_points=MIN_POINTS, cell=PATCH_CELL, bridge=PATCH_BRIDGE):
    """The tape's patch out of points on the table (plane_points): joined in `cell`-sized
    steps across gaps up to 2 x `bridge`, thin lines left out first (drop_lines). With
    `size` (length, width): the patch whose rectangle's sides are closest to it (robot:
    the edge of another table 2.6 m off was wider than the tape); else the widest. Returns
    the points or None."""
    pts = drop_lines(pts, cell)
    if len(pts) < min_points:
        return None
    ij = np.floor((pts[:, :2] - pts[:, :2].min(axis=0)) / cell).astype(int)
    grid = np.zeros(ij.max(axis=0) + 1, np.uint8)
    grid[ij[:, 0], ij[:, 1]] = 1
    r = int(round(bridge / cell))
    grid = cv2.dilate(grid, np.ones((2 * r + 1, 2 * r + 1), np.uint8))
    n, labels = cv2.connectedComponents(grid, connectivity=8)
    part = labels[ij[:, 0], ij[:, 1]]
    best, best_score = None, None
    for k in range(1, n):
        p = pts[part == k]
        if len(p) < min_points:
            continue
        xy = p[:, :2].astype(np.float32)
        if size is not None:
            _, sides, _ = cv2.minAreaRect(xy)
            score = sum(abs(a - b) for a, b in zip(sorted(sides), sorted(size)))
        else:
            score = -cv2.contourArea(cv2.convexHull(xy))
        if best_score is None or score < best_score:
            best, best_score = p, score
    return best


def locate_tape(img, depth, K_color, K_depth, T_base, T_cd, step=2, min_points=MIN_POINTS,
                colour=None, size=None):
    """The taped area from one color + depth frame (colour: see tape_points).

    Returns a dict with img and mask, and when the tape was found: tape (the area's center
    in base_link; z = the tape's height), yaw (direction of the edge closest to base_link's
    x axis, in [-pi/4, pi/4]; turning the base by yaw makes it parallel to that edge),
    length (of that edge, m), width (of the other edge, m), corners (4x2 base_link xy) and
    n (points used). Otherwise "why" says what went wrong. size: the tape's (length,
    width), to pick its patch (pick_patch); None or a 0 in it: the widest patch."""
    pts, z, mask = plane_points(img, depth, K_color, K_depth, T_base, T_cd, step, colour)
    out = {"img": img, "mask": mask}
    if pts is None:
        out["why"] = z
        return out
    if size is not None and min(size) <= 0.0:
        size = None
    pts = pick_patch(pts, size, min_points)
    if pts is None:
        out["why"] = f"no patch of {min_points} or more tape points on the table ({z:.3f} m)"
        return out
    rect = cv2.minAreaRect(pts[:, :2].astype(np.float32))
    corners = cv2.boxPoints(rect).astype(float)
    yaw, length, width = rectangle_edges(corners)
    if min(length, width) < MIN_SIDE:
        out["why"] = (f"the tape's patch is {length:.2f} x {width:.2f} m: too "
                      f"small for the taped area")
        return out
    out.update(tape=np.array([rect[0][0], rect[0][1], z]), yaw=yaw, length=length,
               width=width, corners=corners, n=len(pts))
    return out
