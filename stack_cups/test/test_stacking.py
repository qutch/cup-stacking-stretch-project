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
