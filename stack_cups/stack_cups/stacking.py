"""Pure geometry for choosing the next cup position in a flipped 3-2-1 pyramid."""

import numpy as np

from stack_cups.sim_scene import pyramid_spots


def tape_frame(area):
    """Return the center, long-axis unit vector, and (long, short) extents of a tape hull."""
    points = np.asarray(area, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3:
        raise ValueError("tape area must be a polygon with at least three xy points")
    center = np.mean(points, axis=0)
    _, vectors = np.linalg.eigh(np.cov(points.T))
    axis = vectors[:, -1]
    if axis[0] < 0.0 or (axis[0] == 0.0 and axis[1] < 0.0):
        axis = -axis
    cross = np.array([-axis[1], axis[0]])
    projected = (points - center) @ np.column_stack((axis, cross))
    extents = np.ptp(projected, axis=0)
    if extents[1] > extents[0]:
        axis = cross
        if axis[0] < 0.0 or (axis[0] == 0.0 and axis[1] < 0.0):
            axis = -axis
        cross = np.array([-axis[1], axis[0]])
        projected = (points - center) @ np.column_stack((axis, cross))
        extents = np.ptp(projected, axis=0)
    return center, axis, float(extents[0]), float(extents[1])


def pyramid_slots(center, axis, table_top, cup_height, rim_diameter, gap=0.01):
    """Build ordered placement slots, base row left-to-right, then middle and top."""
    center = np.asarray(center, dtype=float)
    axis = np.asarray(axis, dtype=float)
    norm = np.linalg.norm(axis)
    if center.shape != (2,) or axis.shape != (2,) or norm == 0.0:
        raise ValueError("center and axis must be finite xy vectors")
    if not np.all(np.isfinite(center)) or not np.all(np.isfinite(axis)):
        raise ValueError("center and axis must be finite xy vectors")
    if cup_height <= 0.0 or rim_diameter <= 0.0 or gap < 0.0:
        raise ValueError("cup dimensions must be positive and gap must be nonnegative")
    axis = axis / norm
    poses = pyramid_spots(0.0, 0.0, table_top, cup_height, rim_diameter, gap)
    slots = []
    for i, (offset, _, base_z) in enumerate(poses):
        row = 0 if i < 3 else 1 if i < 5 else 2
        contact_z = base_z - cup_height
        xy = center + offset * axis
        slots.append({
            "index": i,
            "row": row,
            "xy": xy,
            "contact_z": contact_z,
            "center_z": contact_z + cup_height / 2.0,
        })
    return slots


def occupied_slots(slots, cups, xy_tol, z_tol):
    """Indices matched to observed cup centers using xy and height tolerances."""
    if xy_tol <= 0.0 or z_tol <= 0.0:
        raise ValueError("occupancy tolerances must be positive")
    occupied = set()
    for cup in cups:
        point = np.asarray(cup, dtype=float)
        if point.shape != (3,) or not np.all(np.isfinite(point)):
            continue
        candidates = []
        for slot in slots:
            xy_error = float(np.linalg.norm(point[:2] - slot["xy"]))
            z_error = abs(float(point[2] - slot["center_z"]))
            if xy_error <= xy_tol and z_error <= z_tol:
                candidates.append((xy_error / xy_tol + z_error / z_tol, slot["index"]))
        if candidates:
            occupied.add(min(candidates)[1])
    return occupied


def next_slot(slots, cups, xy_tol, z_tol):
    """The first unoccupied slot, or None when all six positions are occupied."""
    occupied = occupied_slots(slots, cups, xy_tol, z_tol)
    return next((slot for slot in slots if slot["index"] not in occupied), None)


def fits_tape(long_extent, short_extent, rim_diameter, gap, margin):
    """Whether the complete base row and one cup width fit inside the taped rectangle."""
    needed_long = 2.0 * (rim_diameter + gap) + rim_diameter + 2.0 * margin
    needed_short = rim_diameter + 2.0 * margin
    return long_extent >= needed_long and short_extent >= needed_short
