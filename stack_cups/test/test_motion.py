import numpy as np
import pytest

from stack_cups import motion as M


def test_base_speed_zero_inside_tol():
    assert M.base_speed(0.002, 0.15, 0.06, 0.1, tol=0.003) == 0.0
    assert M.base_speed(-0.002, 0.15, 0.06, 0.1, tol=0.003) == 0.0


def test_base_speed_sign_and_limits():
    assert M.base_speed(1.0, 0.15, 0.06, 0.1, tol=0.003) == pytest.approx(0.15)  # capped
    assert M.base_speed(0.005, 0.15, 0.06, 0.1, tol=0.003) == pytest.approx(0.06)  # floored
    assert M.base_speed(-1.0, 0.15, 0.06, 0.1, tol=0.003) == pytest.approx(-0.15)
    # sqrt(2*a*d) in between: d=0.05 -> 0.1
    assert M.base_speed(0.05, 0.15, 0.06, 0.1, tol=0.003) == pytest.approx(0.1)


def test_progress_along_heading():
    assert M.progress_along((1.0, 2.0, 0.0), (1.3, 2.4)) == pytest.approx(0.3)
    assert M.progress_along((0.0, 0.0, np.pi / 2), (0.1, -0.2)) == pytest.approx(-0.2)


def test_yaw_for_offset():
    assert M.yaw_reach(0.2, 0.25) == pytest.approx(0.2 * np.sin(0.25))
    assert M.yaw_for_offset(0.02, 0.2, 0.25, sign=1.0) == pytest.approx(np.arcsin(0.1))
    assert M.yaw_for_offset(0.02, 0.2, 0.25, sign=-1.0) == pytest.approx(-np.arcsin(0.1))
    assert M.yaw_for_offset(0.10, 0.2, 0.25, sign=1.0) is None  # beyond reach
    assert M.yaw_for_offset(0.0, 0.2, 0.25, sign=1.0) == 0.0


def test_yaw_for_offset_from_a_turned_wrist():
    L = 0.27
    for sign in (1.0, -1.0):
        for yaw0, dx in ((0.2, 0.03), (0.2, -0.03), (-0.1, 0.02)):
            yaw = M.yaw_for_offset(dx, L, 0.5, sign, current_yaw=yaw0)
            # the grasp point moves by exactly dx from where it was
            moved = sign * L * (np.sin(yaw) - np.sin(yaw0))
            assert moved == pytest.approx(dx)
    # staying put keeps the yaw
    assert M.yaw_for_offset(0.0, L, 0.5, 1.0, current_yaw=0.2) == pytest.approx(0.2)
    # the reach limit counts from straight, not from the current yaw
    assert M.yaw_for_offset(0.05, L, 0.25, 1.0, current_yaw=0.2) is None


def test_robust_center_rejects_spread():
    pts = np.array([[0.50, -0.6, 0.8]] * 4 + [[0.53, -0.6, 0.8]])
    c, spread, ok = M.robust_center(pts, max_spread=0.01)
    assert c == pytest.approx([0.50, -0.6, 0.8]) and not ok and spread == pytest.approx(0.03)
    c, spread, ok = M.robust_center(pts[:4], max_spread=0.01)
    assert ok and spread == pytest.approx(0.0)


def test_base_to_odom():
    out = M.base_to_odom(np.array([1.0, 0.0]), (2.0, 3.0, np.pi / 2))
    assert out == pytest.approx([2.0, 4.0])


def test_odom_to_base_inverts_base_to_odom():
    pose = (2.0, 3.0, np.pi / 2)
    assert M.odom_to_base(np.array([2.0, 4.0]), pose) == pytest.approx([1.0, 0.0])
    p = np.array([0.3, -0.55])
    pose = (-0.08, 0.005, 0.02)
    assert M.odom_to_base(M.base_to_odom(p, pose), pose) == pytest.approx(p)


def test_rotate_about_a_vertical_axis():
    v = M.rotate_about([0.27, 0.0, 0.0], [0.0, 0.0, 1.0], np.pi / 2)
    assert v == pytest.approx([0.0, 0.27, 0.0], abs=1e-9)
    # about -z it turns the other way; the axis component stays
    v = M.rotate_about([0.27, 0.0, 0.1], [0.0, 0.0, -1.0], np.pi / 2)
    assert v == pytest.approx([0.0, -0.27, 0.1], abs=1e-9)


def test_robust_center_can_drop_a_few_bad_samples():
    pts = np.array([[0.50, -0.6, 0.8]] * 4 + [[1.50, -0.6, 0.8]])  # one frame 1 m off
    c, spread, ok = M.robust_center(pts, max_spread=0.03, min_agree=0.6)
    assert ok and c == pytest.approx([0.50, -0.6, 0.8]) and spread == pytest.approx(0.0)
    # two cups half and half: no majority, still a failure
    mixed = np.array([[0.50, -0.6, 0.8]] * 3 + [[0.95, -0.6, 0.8]] * 3)
    assert not M.robust_center(mixed, max_spread=0.03, min_agree=0.6)[2]


# ---------------------------------------------------------------- joint speed caps
CAPS = {"max_joint_speed_m": 0.05, "max_joint_speed_rad": 0.3,
        "max_head_speed_rad": 1.0, "max_arm_speed_m": 0.14}


def test_speed_limited_off_when_joint_caps_are_off():
    pose = {"joint_head_pan": -1.0, "wrist_extension": 0.2}
    assert M.speed_limited(pose, dict(CAPS, max_joint_speed_m=0.0)) is pose


def test_speed_limited_head_and_arm_use_their_own_caps():
    out = M.speed_limited({"joint_head_pan": -1.0, "joint_head_tilt": -0.6,
                           "wrist_extension": 0.2, "joint_lift": 0.8,
                           "joint_wrist_yaw": 0.1}, CAPS)
    assert out["joint_head_pan"] == (-1.0, 1.0, 2.0)
    assert out["joint_head_tilt"] == (-0.6, 1.0, 2.0)
    assert out["wrist_extension"] == (0.2, 0.14, 0.28)
    assert out["joint_lift"] == (0.8, 0.05, 0.1)  # the lift keeps max_joint_speed_m
    assert out["joint_wrist_yaw"] == (0.1, 0.3, 0.6)  # the wrist keeps max_joint_speed_rad


def test_speed_limited_head_and_arm_fall_back_when_their_caps_are_off():
    out = M.speed_limited({"joint_head_pan": -1.0, "wrist_extension": 0.2},
                          dict(CAPS, max_head_speed_rad=0.0, max_arm_speed_m=0.0))
    assert out["joint_head_pan"] == (-1.0, 0.3, 0.6)
    assert out["wrist_extension"] == (0.2, 0.05, 0.1)


def test_polygons_go_to_odom_and_back():
    pose = (0.924, 0.02, np.radians(3.0))
    corners = np.array([[-0.26, -0.56], [0.24, -0.56], [0.24, -0.95], [-0.26, -0.95]])
    odom = M.poly_to_odom(corners, pose)
    assert odom[0] == pytest.approx(M.base_to_odom(corners[0], pose))
    assert M.poly_to_base(odom, pose) == pytest.approx(corners)
    # the base drove 0.5 m back: the same corners are 0.5 m further ahead of it
    back = (pose[0] - 0.5 * np.cos(pose[2]), pose[1] - 0.5 * np.sin(pose[2]), pose[2])
    assert M.poly_to_base(odom, back) == pytest.approx(corners + [0.5, 0.0])
