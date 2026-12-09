"""align._align_wrist (the wrist-yaw finish) against a fake arm: no ROS needed."""

import math

import pytest

from stack_cups import align

ARM_LEN, CFG = 0.27, {"arm_len": 0.27, "max_yaw": 0.25, "yaw_sign": 1.0,
                      "yaw_check_tol": 0.01}


class FakeArm:
    """The grasp point's x follows the wrist yaw; each measurement of the target is off
    by the next value of `noise` (m)."""

    def __init__(self, target_x, noise):
        self.yaw, self.target_x, self.noise, self.turns = 0.0, target_x, list(noise), 0

    def get_logger(self):
        class Log:
            def info(self, msg):
                pass
        return Log()

    def joint_pos(self, name):
        return self.yaw

    def move_joint_precise(self, joint, value, limits, tol):
        self.yaw, self.turns = value, self.turns + 1

    def arm_offsets(self):
        return {"x": ARM_LEN * math.sin(self.yaw)}

    def measure(self):
        return {"tape": (self.target_x + self.noise.pop(0), 0.0, 0.0)}


def test_one_turn_and_one_look_when_the_check_agrees():
    arm = FakeArm(0.03, noise=[0.0])
    align._align_wrist(arm, arm.measure, 0.03, CFG, "tape")
    assert arm.turns == 1 and arm.noise == []


def test_one_noisy_look_is_outvoted():
    # the first check reads 2 cm off (as on the robot); two more looks agree it is fine
    arm = FakeArm(0.03, noise=[-0.02, 0.0, 0.0])
    offs = align._align_wrist(arm, arm.measure, 0.03, CFG, "tape")
    assert arm.turns == 1
    assert offs["x"] == pytest.approx(0.03, abs=1e-6)


def test_turns_again_when_the_looks_agree_it_is_off():
    # the target is really 1.5 cm further than the reading the first turn used
    arm = FakeArm(0.045, noise=[0.0, 0.0, 0.0, 0.0])
    offs = align._align_wrist(arm, arm.measure, 0.03, CFG, "tape")
    assert arm.turns == 2
    assert offs["x"] == pytest.approx(0.045, abs=1e-6)


def test_gives_up_after_three_turns():
    arm = FakeArm(0.03, noise=[0.015] * 3 + [-0.015] * 3 + [0.015] * 3)
    with pytest.raises(RuntimeError, match="after 3 turns"):
        align._align_wrist(arm, arm.measure, 0.03, CFG, "tape")


class FakeBase(FakeArm):
    """FakeArm plus a base that drives the target along x exactly as asked."""

    def drive_by(self, dx, **kw):
        self.target_x -= dx
        return dx


def test_drives_when_the_turned_wrist_cannot_cover_the_offset():
    # real robot: wrist left at yaw +0.169 by an earlier run, spot 3.8 cm further along
    cfg = dict(CFG, use_wrist_yaw=True, align_tol=0.008, max_drives=3, v_max=0.05,
               v_min=0.01, decel=0.05, drive_tol=0.005)
    arm = FakeBase(0.0, [0.0] * 10)
    arm.yaw = 0.169
    arm.target_x = ARM_LEN * math.sin(0.169) + 0.038
    measure = lambda: dict(arm.measure(), spread=0.0)  # noqa: E731
    offs = align.align_arm(arm, measure, arm.arm_offsets(), cfg, key="tape")
    assert abs(arm.target_x - offs["x"]) < 0.01
