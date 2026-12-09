"""Pure-numpy motion math for the cup task (no ROS imports, so it is easy to unit test).

Conventions: odom poses are (x, y, yaw) with yaw in radians; distances in meters.
"""

import numpy as np


def base_speed(remaining, v_max, v_min, decel, tol):
    """Speed command for a base move with `remaining` meters to go (signed).

    Slows down as sqrt(2 * decel * distance) so the base can stop in time, but never
    below v_min (the slowest command that actually moves the base) or above v_max.
    Returns 0 once within `tol` of the target.
    """
    d = abs(remaining)
    if d < tol:
        return 0.0
    return float(np.sign(remaining) * np.clip(np.sqrt(2.0 * decel * d), v_min, v_max))


def progress_along(start, xy):
    """How far the base has moved from `start` (x, y, yaw) along its starting heading."""
    x0, y0, yaw = start
    return float((xy[0] - x0) * np.cos(yaw) + (xy[1] - y0) * np.sin(yaw))


def yaw_reach(arm_len, max_yaw):
    """Largest sideways shift of the grasp point the wrist yaw can make."""
    return float(arm_len * np.sin(max_yaw))


def yaw_for_offset(dx, arm_len, max_yaw, sign, current_yaw=0.0):
    """Wrist yaw that shifts the grasp point by `dx` along the base's x axis from where it
    is now (with the wrist at `current_yaw`), or None if that needs more than `max_yaw`.
    `sign` is +1 or -1: which way a positive yaw shifts it. A yaw y puts the grasp point
    sign * arm_len * sin(y) from where it is with the wrist straight."""
    shift = sign * arm_len * np.sin(current_yaw) + dx  # wanted shift from straight
    if abs(shift) > yaw_reach(arm_len, max_yaw):
        return None
    return float(sign * np.arcsin(shift / arm_len))


def robust_center(points, max_spread, min_agree=1.0):
    """Median of Nx3 points, the largest xy distance of any point from it, and whether
    that spread is within `max_spread`. With min_agree < 1, points farther than
    `max_spread` from the median are dropped when at least that share of the points is
    left (then the median and spread are of those): a few bad samples do not fail a
    measurement the rest agree on."""
    points = np.asarray(points, dtype=float)
    center = np.median(points, axis=0)
    dist = np.linalg.norm(points[:, :2] - center[:2], axis=1)
    keep = dist <= max_spread
    if min_agree < 1.0 and not keep.all() and keep.sum() >= np.ceil(min_agree * len(points)):
        points = points[keep]
        center = np.median(points, axis=0)
        dist = np.linalg.norm(points[:, :2] - center[:2], axis=1)
    spread = float(np.max(dist))
    return center, spread, spread <= max_spread


def rotate_about(v, axis, angle):
    """Vector `v` turned by `angle` (rad, right hand) about the unit `axis` (Rodrigues)."""
    v, a = np.asarray(v, float), np.asarray(axis, float) / np.linalg.norm(axis)
    c, s = np.cos(angle), np.sin(angle)
    return v * c + np.cross(a, v) * s + a * float(a @ v) * (1.0 - c)


def base_to_odom(p_xy, pose):
    """A point's xy in base_link -> its xy in odom, given the base pose (x, y, yaw)."""
    x, y, yaw = pose
    c, s = np.cos(yaw), np.sin(yaw)
    px, py = float(p_xy[0]), float(p_xy[1])
    return np.array([x + c * px - s * py, y + s * px + c * py])


def odom_to_base(p_xy, pose):
    """A point's xy in odom -> its xy in base_link, given the base pose (x, y, yaw)."""
    x, y, yaw = pose
    c, s = np.cos(yaw), np.sin(yaw)
    dx, dy = float(p_xy[0]) - x, float(p_xy[1]) - y
    return np.array([c * dx + s * dy, -s * dx + c * dy])


def poly_to_odom(poly, pose):
    """A polygon's corners (Nx2 xy) in base_link -> in odom, given the base pose."""
    return np.array([base_to_odom(p, pose) for p in np.asarray(poly, dtype=float)])


def poly_to_base(poly, pose):
    """A polygon's corners (Nx2 xy) in odom -> in base_link, given the base pose."""
    return np.array([odom_to_base(p, pose) for p in np.asarray(poly, dtype=float)])


LINEAR_JOINTS = ("joint_lift", "wrist_extension", "joint_arm")
HEAD_JOINTS = ("joint_head_pan", "joint_head_tilt")
ARM_JOINTS = ("wrist_extension", "joint_arm")


def speed_limited(pose, rcfg):
    """`pose` with (position, speed, acceleration) per joint, acceleration twice the
    speed, if max_joint_speed_m and max_joint_speed_rad are both > 0; else unchanged.
    Head joints use max_head_speed_rad and the arm max_arm_speed_m when those are > 0."""
    lin, rot = rcfg["max_joint_speed_m"], rcfg["max_joint_speed_rad"]
    if lin <= 0.0 or rot <= 0.0:
        return pose
    head, arm = rcfg.get("max_head_speed_rad", 0.0), rcfg.get("max_arm_speed_m", 0.0)
    out = {}
    for joint, x in pose.items():
        if joint in HEAD_JOINTS and head > 0.0:
            v = head
        elif joint in ARM_JOINTS and arm > 0.0:
            v = arm
        else:
            v = lin if joint in LINEAR_JOINTS else rot
        out[joint] = (float(x), v, 2.0 * v)
    return out
