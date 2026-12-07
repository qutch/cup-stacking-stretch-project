"""Flip and place one already-grasped cup in the next open 3-2-1 pyramid position."""

import math

import numpy as np
import rclpy

from stack_cups import motion as M
from stack_cups import params
from stack_cups import perception as P
from stack_cups import stacking as S
from stack_cups import tape as TP
from stack_cups.align import align_arm
from stack_cups.head_camera import HeadCamera
from stack_cups.robot import CupRobot, StopRequested, exit_process
from stack_cups.task import apply_overrides, Task

BASE_FRAME = "base_link"
GRASP_FRAME = "link_grasp_center"
ROLL_LIMITS = (-math.pi, math.pi)


class PlaceCup(Task):
    name = "place_cup"

    def __init__(self, robot):
        super().__init__(robot)
        self.phase = "START"
        self.t_start = None

    def setup(self, camera=None, **overrides):
        """Read the parameters (`overrides` replace some, as stack_pyramid does) and
        use `camera`, or a new HeadCamera. The robot must be started."""
        cfg = {k: self.param(k, v) for k, v in
               {**params.CUP, **params.FIND_CUP, **params.PLACE_CUP}.items()}
        self.cfg = apply_overrides(cfg, overrides)
        self.camera = camera or HeadCamera(self.robot)

    def log(self, text):
        self.get_logger().info(text)

    def set_phase(self, phase, text=""):
        now = self.now()
        if self.t_start is None:
            self.t_start = now
        self.phase = phase
        self.log(f"[{phase}] {text}" if text else f"[{phase}]")

    def wait_for_data(self):
        self.set_phase("START", "waiting for head-camera data, TF and odometry")
        t0 = self.now()
        while rclpy.ok():
            missing = self.camera.missing(BASE_FRAME)
            if self.odom_pose() is None:
                missing.append(f"odometry on {self.odom_topic}")
            if not missing:
                return
            if self.now() - t0 > 30.0 or self.clock_stalled():
                raise RuntimeError(f"robot data unavailable after 30 s: {', '.join(missing)}")
            self._idle(0.1)
        raise RuntimeError("ROS shut down while waiting for robot data")

    def observe(self):
        """One stopped scene observation: tape, table height and red cups in the tape."""
        self.sleep(self.cfg["settle_s"])
        if not self.camera.wait_new_depth(1):
            raise RuntimeError("no fresh depth frame while observing the stacking area")
        snap, why = self.camera.snapshot(BASE_FRAME)
        if snap is None:
            raise RuntimeError(f"cannot observe the stacking area: {why}")
        tape_opts = {"hue_min": self.cfg["tape_hue_min"],
                     "hue_max": self.cfg["tape_hue_max"],
                     "sat_min": self.cfg["tape_sat_min"],
                     "val_min": self.cfg["tape_val_min"]}
        # The rectangle fitted to the tape (tape.locate_tape, as carry_to_stack finds it),
        # not the hull of the biggest blue patch: a cup placed on the tape cuts its strip,
        # so the patch was only part of the tape, its center and so every spot moved, and
        # the next run did not see the placed cup in its spot (sim: put the next cup on it)
        tape = TP.locate_tape(snap["img"], snap["depth"], snap["K_color"], snap["K_depth"],
                              snap["T_base"], snap["T_cd"], colour=tape_opts,
                              size=(self.cfg["tape_length"], self.cfg["tape_width"]))
        if "tape" not in tape:
            raise RuntimeError(f"stacking tape is not visible: {tape.get('why')}")
        area = np.asarray(tape["corners"], dtype=np.float32)
        table_top = float(tape["tape"][2])
        red_opts = {"hue_width": self.cfg["red_hue_width"],
                    "sat_min": self.cfg["red_sat_min"], "val_min": self.cfg["red_val_min"]}
        cups, _ = P.find_cups(
            snap["img"], snap["depth"], snap["K_color"], snap["K_depth"],
            snap["T_base"], snap["T_cd"], red=red_opts,
            min_area=self.cfg["red_min_area"],
            split={"min_rise": self.cfg["split_min_rise"]})
        grasp = self.lookup(BASE_FRAME, GRASP_FRAME)
        if grasp is None:
            raise RuntimeError(f"could not read {GRASP_FRAME} while observing the pyramid")
        held_radius = max(0.08, self.cfg["cup_height"] / 2.0)
        placed = [cup for cup in cups if P.in_area(cup["cup"][:2], area)
                  and np.linalg.norm(cup["cup"] - grasp[1]) > held_radius]
        return snap, area, float(table_top), placed

    def make_slots(self, area, table_top):
        # The row along the tape edge the base is parked parallel to, not along the
        # tape's longest side (see stacking.row_frame)
        c = self.cfg
        center, axis, along, across = S.row_frame(area, c["stack_row_from_edge"])
        if not S.fits_tape(along, across, c["cup_rim_diameter"],
                           c["stack_gap"], c["stack_area_margin"],
                           c["stack_base_cups"]):
            raise RuntimeError(f"pyramid does not fit the visible tape "
                               f"({along:.2f} m along the robot x {across:.2f} m)")
        self.log(f"[SELECT] tape {along:.2f} m along the robot x {across:.2f} m across; base "
                 f"row centered at base_link ({center[0]:+.3f}, {center[1]:+.3f}), "
                 f"{math.degrees(math.atan2(axis[1], axis[0])):+.1f} deg from the base's x "
                 f"axis")
        slots = S.pyramid_slots(center, axis, table_top, c["cup_height"],
                                c["cup_rim_diameter"], c["stack_gap"],
                                c["stack_base_cups"])
        pose = self.odom_pose()
        for slot in slots:
            slot["xy"] = M.base_to_odom(slot["xy"], pose)
        return slots

    def spot_blocked(self, points, xy, slot):
        """Depth points standing on a slot (base_link xy), or 0 when it is clear."""
        n = S.spot_points(points, xy, slot["contact_z"], self.cfg["cup_height"],
                          0.75 * self.cfg["cup_rim_diameter"] / 2.0)
        return n if n >= self.cfg["stack_spot_min_points"] else 0

    def cup_positions_odom(self, cups):
        pose = self.odom_pose()
        return [np.r_[M.base_to_odom(cup["cup"][:2], pose), cup["cup"][2]]
                for cup in cups]

    def flip_held_cup(self):
        c = self.cfg
        finger = self.joint_pos("joint_gripper_finger_left")
        roll = self.joint_pos("joint_wrist_roll")
        yaw = self.joint_pos("joint_wrist_yaw")
        pitch = self.joint_pos("joint_wrist_pitch")
        lift = self.joint_pos("joint_lift")
        extension = self.joint_pos("wrist_extension")
        if any(value is None for value in (finger, roll, yaw, pitch, lift, extension)):
            raise RuntimeError("cannot verify the held cup or read the flip joints")
        if not 0.0 <= c["grasp_height"] <= c["cup_height"]:
            raise RuntimeError("grasp_height must be between zero and cup_height to place")
        if abs(yaw) > 0.1 or abs(pitch) > 0.1 or abs(roll) > 0.1:
            raise RuntimeError("the assumed upright cup must start with wrist yaw, pitch and "
                               "roll near zero")
        if extension > 0.03:
            self.move_joint_precise("joint_lift", max(lift, c["stack_flip_lift"]), (0.0, 1.1))
            self.move_joint_precise("wrist_extension", 0.0, (0.0, 0.52))
        else:
            self.move_joint_precise("joint_lift", max(lift, c["stack_flip_lift"]), (0.0, 1.1))
        target = math.atan2(math.sin(roll + math.pi), math.cos(roll + math.pi))
        self.log(f"[FLIP] rotating the held cup to wrist roll {target:+.3f} rad")
        self.move_joint_precise("joint_wrist_roll", target, ROLL_LIMITS, tol=0.02)
        actual = self.joint_pos("joint_wrist_roll")
        finger_after = self.joint_pos("joint_gripper_finger_left")
        if actual is None or abs(math.atan2(math.sin(actual - target),
                                            math.cos(actual - target))) > 0.05:
            raise RuntimeError("wrist roll did not reach the inverted-cup orientation")
        if finger_after is None or finger - finger_after > c["grasp_slip_tol"]:
            raise RuntimeError("the cup may have slipped during the flip")

    def place_one(self):
        self.wait_for_data()
        self.enter_navigation_mode()
        self.set_phase("AIM", "pointing the head camera at the taped stacking area")
        self.move({"joint_head_pan": self.cfg["place_head_pan"],
                   "joint_head_tilt": self.cfg["place_head_tilt"]})
        self.wait_joint_still("joint_head_pan")
        self.wait_joint_still("joint_head_tilt")

        snap, area, table_top, cups = self.observe()
        slots = self.make_slots(area, table_top)
        cup_positions = self.cup_positions_odom(cups)
        taken = S.occupied_slots(slots, cup_positions, self.cfg["stack_spot_xy_tol"],
                                 self.cfg["stack_spot_z_tol"])
        # A spot with a cup-sized pile of depth points on it is taken too: the red
        # detection can miss a placed cup (real robot: 0 placed cups seen, cup 2 was put
        # on cup 1)
        points = P.to_base(P.backproject(snap["depth"], snap["K_depth"], step=2),
                           *snap["T_base"])
        pose = self.odom_pose()
        for s in slots:
            if s["index"] in taken:
                continue
            n = self.spot_blocked(points, M.odom_to_base(s["xy"], pose), s)
            if n:
                taken.add(s["index"])
                self.log(f"[SELECT] position {s['index'] + 1}: {n} depth points stand on "
                         f"it (not seen as a red cup): taken")
        seen = ", ".join(f"({q[0]:+.3f}, {q[1]:+.3f}, z {q[2]:.3f})"
                         for q in cup_positions) or "none"
        self.log(f"[SELECT] red cups in the tape at odom: {seen}; positions taken: "
                 f"{sorted(k + 1 for k in taken) or 'none'}")
        slot = next((s for s in slots if s["index"] not in taken), None)
        if slot is None:
            raise RuntimeError(f"all {len(slots)} pyramid positions are already occupied")
        self.log(f"[SELECT] next position {slot['index'] + 1}/{len(slots)}, "
                 f"row {slot['row'] + 1}; {len(cup_positions)} placed cups detected")

        if self.cfg["place_flip"]:
            self.confirm(f"flip the held cup for position {slot['index'] + 1}")
            self.set_phase("FLIP", "raising, retracting and inverting the held upright cup")
            self.flip_held_cup()
        else:
            self.log("[FLIP] skipped (place_flip false): the cup is already held rim down")
        offsets = self.arm_offsets(BASE_FRAME, GRASP_FRAME)
        if offsets is None:
            raise RuntimeError(f"could not read {GRASP_FRAME} from TF after flipping")

        def measure_spot():
            pose = self.odom_pose()
            xy = M.odom_to_base(slot["xy"], pose)
            return {"spot": np.array([xy[0], xy[1], slot["contact_z"]]),
                    "spread": 0.0, "pose": pose, "odom_point": slot["xy"]}

        self.confirm(f"align the arm over pyramid position {slot['index'] + 1}")
        self.set_phase("ALIGN", "lining the arm up with the selected pyramid position")
        offsets = align_arm(self, measure_spot, offsets, self.cfg, key="spot")
        spot = measure_spot()["spot"]
        # the grasp point sits grasp_height from the end the cup stood on: flipped, that
        # end is up; picked up standing rim down, it is the rim, now at the bottom
        target_grasp_z = slot["contact_z"] + (
            self.cfg["cup_height"] - self.cfg["grasp_height"] if self.cfg["place_flip"]
            else self.cfg["grasp_height"])
        # Let go stack_release_drop above contact: the gently held cup slips down in the
        # fingers (sim: its rim 1 cm lower than grasp_height says), so lowering it all the
        # way pushed its rim into the table, tipped it in the fingers, and it fell over
        # when let go (sim, 2 of 6 placements). A short drop lands it rim down.
        target_grasp_z += self.cfg["stack_release_drop"]

        snap, _, _, _ = self.observe()
        points = P.to_base(P.backproject(snap["depth"], snap["K_depth"], step=2),
                           *snap["T_base"])
        n = self.spot_blocked(points, spot[:2], slot)
        if n:
            raise RuntimeError(f"position {slot['index'] + 1} is not clear: {n} depth points "
                               f"stand on it (a cup or something else is already there)")
        edge = P.table_edge_distance(points, spot[0], 0.30, table_top + 0.02)
        # plan_reach's table-edge rule is find_cup's: it lowers the open gripper to grasp
        # height while retracted. Here the retracted arm only comes down until the held cup
        # is stack_approach_clearance above its contact height, so it cannot come down on
        # the table's edge. (Real robot: parked closer for the second cup, position 2 was
        # refused with the edge 0.45 m out and the retracted gripper reaching 0.44 m.)
        if edge is not None and S.retracted_lowering_clears(
                slot["contact_z"], self.cfg["stack_approach_clearance"], table_top):
            self.log(f"[PLACE] table edge {edge:.2f} m out: not a limit, the held cup stays "
                     f"{slot['contact_z'] + self.cfg['stack_approach_clearance'] - table_top:.2f}"
                     f" m above the table top while the arm is retracted")
            edge = None
        reach_target = np.array([spot[0], spot[1], target_grasp_z])
        plan, why = P.plan_reach(reach_target, self.cfg["cup_rim_diameter"] / 2.0,
                                 table_top, edge, offsets)
        if plan is None:
            raise RuntimeError(f"not safe to place at position {slot['index'] + 1}: {why}")
        elevated_lift = plan["lift"] + self.cfg["stack_approach_clearance"]
        # After letting go, raise the open fingers above the placed cup's top before pulling
        # the arm in: 2 cm up they were still beside the cup, and with the wrist turned
        # (0.17 rad for position 1) a fingertip caught it and dragged it off the table (sim)
        above_grasp = self.cfg["cup_height"] - (target_grasp_z - slot["contact_z"])
        clear_lift = plan["lift"] + above_grasp + self.cfg["stack_approach_clearance"]
        if max(elevated_lift, clear_lift) > 1.1:
            raise RuntimeError(f"lift {max(elevated_lift, clear_lift):.3f} m to clear the placed "
                               f"cup exceeds the safe lift range")

        self.confirm(f"lower and release the inverted cup at position {slot['index'] + 1}")
        self.set_phase("PLACE", f"lowering the inverted cup into position "
                                f"{slot['index'] + 1}/{len(slots)}")
        self.move_joint_precise("joint_lift", elevated_lift, (0.0, 1.1))
        self.move_joint_precise("wrist_extension", plan["extension"], (0.0, 0.52))
        self.move_joint_precise("joint_lift", plan["lift"], (0.0, 1.1))
        # Let go by opening a little past the hold, not all the way: fully open, the
        # fingers pushed the neighboring cups apart (S.release_opening)
        held = self.joint_pos("joint_gripper_finger_left")
        release = S.release_opening(held, self.cfg["place_release_open"],
                                    self.cfg["gripper_open"])
        self.log(f"[PLACE] letting go: fingers "
                 f"{'unknown' if held is None else f'{held:+.3f}'} -> {release:+.3f} "
                 f"(fully open {self.cfg['gripper_open']:+.3f})")
        self.move({"joint_gripper_finger_left": release})
        self.wait_joint_still("joint_gripper_finger_left")
        self.move_joint_precise("joint_lift", clear_lift, (0.0, 1.1))
        self.move_joint_precise("wrist_extension", 0.0, (0.0, 0.52))

        verify_snap, verify_area, _, verify_cups = self.observe()
        verified_cups = [cup for cup in verify_cups
                         if P.in_area(cup["cup"][:2], verify_area)]
        verified_positions = self.cup_positions_odom(verified_cups)
        occupied = S.occupied_slots(slots, verified_positions,
                                    self.cfg["stack_spot_xy_tol"],
                                    self.cfg["stack_spot_z_tol"])
        if slot["index"] not in occupied:
            # The red detection does not separate a cup resting on two others from them
            # (sim: the finished 2-1 pyramid was seen as two cups at z 0.86, between the
            # rows). Depth points standing on the spot, as SELECT counts them, show it.
            points = P.to_base(P.backproject(verify_snap["depth"], verify_snap["K_depth"],
                                             step=2), *verify_snap["T_base"])
            n = self.spot_blocked(points, M.odom_to_base(slot["xy"], self.odom_pose()), slot)
            if n:
                self.log(f"[VERIFY] position {slot['index'] + 1}: not seen as a red cup, but "
                         f"{n} depth points stand on it: taken as placed")
                occupied.add(slot["index"])
        if slot["index"] not in occupied:
            seen = ", ".join(f"({q[0]:+.3f}, {q[1]:+.3f}, z {q[2]:.3f})"
                             for q in verified_positions) or "none"
            raise RuntimeError(f"released cup was not detected in pyramid position "
                               f"{slot['index'] + 1}: expected at odom ({slot['xy'][0]:+.3f}, "
                               f"{slot['xy'][1]:+.3f}, z {slot['center_z']:.3f}); cups seen in "
                               f"the tape: {seen}")
        self.set_phase("DONE", f"cup placed and verified in position "
                               f"{slot['index'] + 1}/{len(slots)}")

    def run(self):
        try:
            self.place_one()
        except StopRequested as e:
            self.safe_stop()
            self.set_phase("STOPPED", str(e))
        except Exception as e:  # noqa: BLE001 - stop and report all placement failures
            self.safe_stop()
            self.set_phase("FAILED", str(e))
        self.log(f"[timing] total {self.now() - self.t_start:.1f} s")


def main():
    robot = CupRobot()
    node = PlaceCup(robot)
    try:
        robot.start(node.name)
        node.setup()
        node.run()
    except KeyboardInterrupt:
        if hasattr(robot, "cmd_vel_pub"):
            node.get_logger().error("STOP: Ctrl+C")
    finally:
        if hasattr(robot, "cmd_vel_pub"):
            robot.safe_stop()
    exit_process(0 if node.phase == "DONE" else 1)


if __name__ == "__main__":
    main()
