"""Pure geometry for choosing the next cup position in a flipped 3-2-1 pyramid."""

import numpy as np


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


def row_frame(corners, row_from_edge=0.0):
    """Where the pyramid's base row goes in the taped rectangle (4 corners in order around
    it, base_link xy; the robot is at the origin): (center, axis, along, across).

    The row runs along the rectangle's edge closest to base_link's x axis, the edge
    carry_to_stack parks the base parallel to, so the row is parallel to the robot and
    every cup in it is the same reach away. (Its longest side, as tape_frame takes it,
    pointed away from the robot on the real robot: blue things beyond the table joined
    the tape into a 0.33 x 1.38 m "tape", and the cups went in a line along the arm.)
    along and across are the rectangle's extents along and across the row.

    row_from_edge 0: the row is centered in the rectangle. Over 0: the row's center line
    is that far in from the rectangle's edge nearest the robot, centered along that edge,
    so blue beyond the table that stretches the rectangle away from the robot does not move
    the spots (it moved them by 34 cm between two runs on the real robot)."""
    c = np.asarray(corners, dtype=float)
    if c.shape != (4, 2) or not np.all(np.isfinite(c)):
        raise ValueError("the taped rectangle needs 4 finite xy corners")
    edges = [(c[i], c[(i + 1) % 4]) for i in range(4)]

    def tilt(edge):  # the edge's angle from the x axis, as a line: in [0, pi/2]
        d = edge[1] - edge[0]
        a = abs(np.arctan2(d[1], d[0])) % np.pi
        return min(a, np.pi - a)

    order = sorted(range(4), key=lambda i: tilt(edges[i]))
    near_x = [edges[i] for i in order[:2]]  # the two opposite edges closest to x
    near = min(near_x, key=lambda e: float(np.linalg.norm((e[0] + e[1]) / 2.0)))
    d = near[1] - near[0]
    along = float(np.linalg.norm(d))
    if along == 0.0:
        raise ValueError("the taped rectangle has a zero-length edge")
    axis = d / along
    if axis[0] < 0.0 or (axis[0] == 0.0 and axis[1] < 0.0):
        axis = -axis  # slots go in +x order, as tape_frame gives them
    other = edges[order[2]]
    across = float(np.linalg.norm(other[1] - other[0]))
    center = c.mean(axis=0)
    if row_from_edge > 0.0:
        mid = (near[0] + near[1]) / 2.0
        inward = np.array([-axis[1], axis[0]])
        if float(np.dot(center - mid, inward)) < 0.0:
            inward = -inward
        center = mid + row_from_edge * inward
    return center, axis, along, across


def release_opening(held, open_by, full_open):
    """Finger position to let go of a placed cup: `open_by` past where the fingers hold it
    (`held`), never past `full_open`; `full_open` when the held position is unknown.
    Opening all the way pushed the cup next to it in the pyramid: the fingers open along
    the row, and a base-row neighbor is only ~2.7 cm away at grasp height."""
    if held is None:
        return float(full_open)
    return float(min(full_open, held + open_by))


def pyramid_slots(center, axis, table_top, cup_height, rim_diameter, gap=0.01, base=3):
    """Ordered placement slots of a flipped pyramid with `base` cups in its bottom row:
    the base row along `axis`, left to right, then each row up (one cup fewer, every cup
    centered between the two below it, its rim on their upturned bases). base=3 is the
    3-2-1 layout of the sim scene; base=2 is 2-1 (3 cups)."""
    center = np.asarray(center, dtype=float)
    axis = np.asarray(axis, dtype=float)
    norm = np.linalg.norm(axis)
    if center.shape != (2,) or axis.shape != (2,) or norm == 0.0:
        raise ValueError("center and axis must be finite xy vectors")
    if not np.all(np.isfinite(center)) or not np.all(np.isfinite(axis)):
        raise ValueError("center and axis must be finite xy vectors")
    if cup_height <= 0.0 or rim_diameter <= 0.0 or gap < 0.0:
        raise ValueError("cup dimensions must be positive and gap must be nonnegative")
    if int(base) < 1:
        raise ValueError("a pyramid needs at least one base cup")
    axis = axis / norm
    step = rim_diameter + gap
    slots = []
    for row in range(int(base)):
        count = int(base) - row
        for k in range(count):
            contact_z = table_top + row * cup_height
            slots.append({
                "index": len(slots),
                "row": row,
                "xy": center + (k - (count - 1) / 2.0) * step * axis,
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
    """The first unoccupied slot, or None when every position is occupied."""
    occupied = occupied_slots(slots, cups, xy_tol, z_tol)
    return next((slot for slot in slots if slot["index"] not in occupied), None)


def spot_points(points, xy, contact_z, cup_height, radius, above=0.03):
    """How many depth points (Nx3, in the frame of `xy`) stand on a spot: within `radius`
    of xy, from `above` over contact_z up to a cup height and a bit over it. A cup there
    puts many there, seen as a red cup or not; the table or the tops of the cups a spot
    rests on (at contact_z) do not."""
    points = np.asarray(points, dtype=float)
    if len(points) == 0:
        return 0
    d = np.linalg.norm(points[:, :2] - np.asarray(xy, dtype=float)[:2], axis=1)
    z = points[:, 2]
    return int(np.count_nonzero((d < radius) & (z > contact_z + above)
                                & (z < contact_z + cup_height + 0.05)))


def retracted_lowering_clears(contact_z, approach_clearance, table_top, margin=0.01):
    """Whether the held cup stays above the table top while the retracted arm comes down
    to the approach height (the held cup's lower end `approach_clearance` above
    `contact_z`, the fingers higher still). Then nothing comes down onto the table, and the
    table edge does not have to be clear of the retracted gripper."""
    return contact_z + approach_clearance >= table_top + margin


def fits_tape(long_extent, short_extent, rim_diameter, gap, margin, base=3):
    """Whether the complete base row (`base` cups) and one cup width fit inside the taped
    rectangle."""
    needed_long = (int(base) - 1) * (rim_diameter + gap) + rim_diameter + 2.0 * margin
    needed_short = rim_diameter + 2.0 * margin
    return long_extent >= needed_long and short_extent >= needed_short
