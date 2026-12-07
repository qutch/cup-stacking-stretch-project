"""survey.py: remembering where the loose cups are (no ROS)."""

import numpy as np
import pytest

from stack_cups import survey as SV


def test_sightings_of_one_cup_from_several_poses_are_one_cup():
    rng = np.random.default_rng(0)
    near = [np.array([0.20, -0.70]) + rng.normal(0, 0.01, 2) for _ in range(6)]
    far = [np.array([-1.30, -0.75]) + rng.normal(0, 0.02, 2) for _ in range(3)]
    noise = [np.array([0.9, -1.0])]  # one stray red blob, seen once
    cups = SV.merge_sightings(near + far + noise, radius=0.07, min_seen=2)
    assert len(cups) == 2
    (xy0, n0), (xy1, n1) = cups
    assert n0 == 6 and xy0 == pytest.approx([0.20, -0.70], abs=0.02)
    assert n1 == 3 and xy1 == pytest.approx([-1.30, -0.75], abs=0.04)


def test_two_cups_rim_to_rim_stay_two():
    a, b = np.array([0.0, -0.7]), np.array([0.095, -0.7])
    cups = SV.merge_sightings([a, b, a, b, a, b], radius=0.07, min_seen=2)
    assert len(cups) == 2


def test_next_cup_is_the_nearest_and_forget_drops_the_picked_one():
    cups = [np.array([0.2, -0.7]), np.array([-1.3, -0.75]), np.array([-0.4, -0.7])]
    at_tape = np.array([1.1, 0.0])
    assert SV.next_cup(cups, at_tape) == pytest.approx([0.2, -0.7])
    left = SV.forget(cups, np.array([0.23, -0.69]))  # picked a few cm from where it was seen
    assert len(left) == 2
    assert SV.next_cup(left, at_tape) == pytest.approx([-0.4, -0.7])
    assert SV.next_cup([], at_tape) is None
    assert len(SV.forget(cups, None)) == 3
