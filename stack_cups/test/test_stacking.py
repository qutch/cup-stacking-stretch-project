"""Pure geometry and occupancy tests for pyramid placement."""

import numpy as np
import pytest

from stack_cups import stacking as S


def test_tape_frame_finds_long_axis_and_center():
    area = np.array([[0.92, -0.58], [1.40, -0.58], [1.40, -0.88], [0.92, -0.88]])
    center, axis, long_extent, short_extent = S.tape_frame(area)
    assert center == pytest.approx([1.16, -0.73])
    assert axis == pytest.approx([1.0, 0.0])
    assert long_extent == pytest.approx(0.48)
    assert short_extent == pytest.approx(0.30)


def test_pyramid_slots_match_the_sim_scene_layout():
    slots = S.pyramid_slots([1.0, -0.7], [1.0, 0.0], 0.74, 0.12, 0.095)
    assert [slot["xy"][0] for slot in slots] == pytest.approx(
        [0.895, 1.0, 1.105, 0.9475, 1.0525, 1.0])
    assert [slot["contact_z"] for slot in slots] == pytest.approx(
        [0.74, 0.74, 0.74, 0.86, 0.86, 0.98])
    assert [slot["center_z"] for slot in slots] == pytest.approx(
        [0.80, 0.80, 0.80, 0.92, 0.92, 1.04])


def test_next_slot_skips_detected_base_and_middle_cups():
    slots = S.pyramid_slots([1.0, -0.7], [1.0, 0.0], 0.74, 0.12, 0.095)
    cups = [slots[i]["xy"].tolist() + [slots[i]["center_z"]] for i in (0, 3)]
    assert S.next_slot(slots, cups, xy_tol=0.05, z_tol=0.04)["index"] == 1


def test_nearby_cup_at_wrong_height_does_not_occupy_slot():
    slots = S.pyramid_slots([1.0, -0.7], [1.0, 0.0], 0.74, 0.12, 0.095)
    cup = slots[0]["xy"].tolist() + [slots[0]["center_z"] + 0.08]
    assert S.next_slot(slots, [cup], xy_tol=0.05, z_tol=0.04)["index"] == 0


def test_pyramid_must_fit_inside_the_detected_tape():
    assert S.fits_tape(0.48, 0.30, 0.095, 0.01, 0.01)
    assert not S.fits_tape(0.20, 0.30, 0.095, 0.01, 0.01)


def test_two_base_cups_make_a_2_1_pyramid():
    slots = S.pyramid_slots([0.0, -0.7], [1.0, 0.0], 0.74, 0.12, 0.095, gap=0.01, base=2)
    assert [s["row"] for s in slots] == [0, 0, 1]
    step = 0.095 + 0.01
    assert slots[0]["xy"] == pytest.approx([-step / 2, -0.7])
    assert slots[1]["xy"] == pytest.approx([step / 2, -0.7])
    assert slots[2]["xy"] == pytest.approx([0.0, -0.7])  # centered over the two below
    assert slots[0]["contact_z"] == pytest.approx(0.74)  # on the table
    assert slots[2]["contact_z"] == pytest.approx(0.74 + 0.12)  # on their upturned bases
    assert S.fits_tape(0.22, 0.12, 0.095, 0.01, 0.01, base=2)
    assert not S.fits_tape(0.22, 0.12, 0.095, 0.01, 0.01, base=3)


def test_placed_cup_a_few_cm_off_still_takes_its_spot():
    # real robot: cup 1 seen 4.4 cm off spot 1 (toward the robot) after the base moved
    slots = S.pyramid_slots([-0.07, -0.72], [1.0, 0.0], 0.73, 0.12, 0.095, gap=0.01, base=2)
    cup1 = [-0.126, -0.676, 0.795]
    assert S.occupied_slots(slots, [cup1], 0.06, 0.05) == {0}
    assert S.next_slot(slots, [cup1], 0.06, 0.05)["index"] == 1
    # a cup between the two base spots belongs to one of them, not to the top spot
    assert S.occupied_slots(slots, [[-0.07, -0.72, 0.79]], 0.06, 0.05) in ({0}, {1})


def test_retracted_lowering_clears_the_table():
    # base row: the held cup comes down to 2 cm above the table top
    assert S.retracted_lowering_clears(0.73, 0.02, 0.73)
    # top row: on the base cups, well above the table
    assert S.retracted_lowering_clears(0.85, 0.02, 0.73)
    # no approach clearance: the cup would come down to the table, the edge matters
    assert not S.retracted_lowering_clears(0.73, 0.0, 0.73)


def _cup_points(xy, bottom_z, height=0.12, radius=0.045, n=400, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.uniform(0, 2 * np.pi, n)
    r = radius * np.sqrt(rng.uniform(0, 1, n))
    z = rng.uniform(bottom_z, bottom_z + height, n)
    return np.c_[xy[0] + r * np.cos(a), xy[1] + r * np.sin(a), z]


def test_a_cup_on_a_spot_shows_in_depth():
    table = np.c_[np.random.default_rng(1).uniform(-0.3, 0.2, (3000, 2)) + [0, -0.7],
                  np.full(3000, 0.73) + np.random.default_rng(2).normal(0, 0.004, 3000)]
    slots = S.pyramid_slots([-0.07, -0.72], [1.0, 0.0], 0.73, 0.12, 0.095, gap=0.01, base=2)
    r = 0.75 * 0.095 / 2
    # empty tape: every spot clear
    assert all(S.spot_points(table, s["xy"], s["contact_z"], 0.12, r) == 0 for s in slots)
    # cup 1 on spot 1: spot 1 taken, spot 2 and the top spot clear (its top is at the top
    # spot's contact height)
    pts = np.r_[table, _cup_points(slots[0]["xy"], 0.73)]
    assert S.spot_points(pts, slots[0]["xy"], 0.73, 0.12, r) > 100
    assert S.spot_points(pts, slots[1]["xy"], 0.73, 0.12, r) == 0
    assert S.spot_points(pts, slots[2]["xy"], slots[2]["contact_z"], 0.12, r) == 0
    # both base cups: the top spot is still clear; a cup on it is not
    pts = np.r_[pts, _cup_points(slots[1]["xy"], 0.73, seed=3)]
    assert S.spot_points(pts, slots[2]["xy"], slots[2]["contact_z"], 0.12, r) == 0
    pts = np.r_[pts, _cup_points(slots[2]["xy"], 0.85, seed=4)]
    assert S.spot_points(pts, slots[2]["xy"], slots[2]["contact_z"], 0.12, r) > 100


def test_row_runs_along_the_tape_edge_the_robot_is_parked_parallel_to():
    # real robot: blue beyond the table joined the tape into a 0.33 x 1.38 m rectangle,
    # its long side pointing away from the robot (along the arm, -y)
    corners = [[0.225, -0.583], [0.36, -1.952], [0.684, -1.92], [0.55, -0.551]]
    center, axis, along, across = S.row_frame(corners)
    assert abs(axis[0]) > 0.99  # along the base's x axis, not along the arm
    assert along == pytest.approx(0.33, abs=0.01)
    assert across == pytest.approx(1.38, abs=0.01)
    # anchored to the near edge: the row stays 11 cm inside it, wherever the far edge is
    center, axis, _, _ = S.row_frame(corners, row_from_edge=0.11)
    # 11 cm from the near edge's midpoint, square to it, away from the robot
    assert center == pytest.approx([0.3875 + 0.11 * axis[1], -0.567 - 0.11 * axis[0]],
                                   abs=0.002)
    far = [[0.225, -0.583], [0.30, -1.30], [0.62, -1.27], [0.55, -0.551]]
    assert S.row_frame(far, 0.11)[0] == pytest.approx(center, abs=0.01)


def test_row_frame_matches_tape_frame_for_the_sim_tape():
    area = np.array([[0.92, -0.58], [1.40, -0.58], [1.40, -0.88], [0.92, -0.88]])
    center, axis, along, across = S.row_frame(area)
    assert center == pytest.approx([1.16, -0.73])
    assert axis == pytest.approx([1.0, 0.0])
    assert (along, across) == pytest.approx((0.48, 0.30))
    # a tape deeper than it is wide still gets a row parallel to the robot
    deep = np.array([[0.92, -0.58], [1.10, -0.58], [1.10, -1.10], [0.92, -1.10]])
    assert S.row_frame(deep)[1] == pytest.approx([1.0, 0.0])


def test_release_opens_a_little_past_the_hold_not_all_the_way():
    # real robot: fingers hold a cup at +0.052 (first touch +0.070), fully open is 0.45
    assert S.release_opening(0.052, 0.10, 0.45) == pytest.approx(0.152)
    assert S.release_opening(0.40, 0.10, 0.45) == pytest.approx(0.45)  # capped
    assert S.release_opening(None, 0.10, 0.45) == pytest.approx(0.45)  # unknown: open fully
    # sim: 1.0 keeps opening to gripper_open
    assert S.release_opening(0.20, 1.0, 0.3) == pytest.approx(0.3)
