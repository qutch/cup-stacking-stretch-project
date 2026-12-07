"""Carry the cup in the gripper to the stacking area and park lined up with the taped area's
center (roadmap task 2).

Starts with a cup held in the carry pose, where task 1 leaves it (roadmap 1.9; in the sim,
sim/handoff_cup.py stands in for task 1's pick-up). Phases (each logged as it starts):
  1. START     - camera, TF, odometry and joint states; is a cup in the gripper?
  2. LOCALIZE  - (2.2) if AMCL has no pose yet, give it start_pose (where the robot was when
                 its driver started) combined with the odometry since then
  3. NAVIGATE  - (2.3-2.5) Nav2 to stacking_pose, with an outline that includes the arm and
                 the cup; stops at once if the grip changes (the cup slipped or fell)
  4. FIND_TAPE - (2.1) point the head where the tape should be and find it (if it is not
                 in view, try each of tape_search_pans)
  5. SQUARE    - (2.6) turn in place until the base is parallel to the tape's edge; if the
                 taped area's center is not about reach_target of arm extension away
                 (Nav2 stops up to ~25 cm off), sidestep and square up again
  6. ALIGN     - (2.6) drive along the table until the cup is within the wrist yaw's reach
                 of the line through the taped area's center, then turn the wrist to put
                 it on the line (find_cup's align_arm), measuring the tape fresh (stopped,
                 head on it) before each drive and after the turn
  7. DONE / FAILED / STOPPED; exit code 0 only on DONE
The robot ends where task 4 places from: the cup on the line through the area's center
that the arm reaches along, the base parallel to the tape, the cup still in the carry pose
except for the wrist yaw (at most max_yaw, the cup still upright).

Needs Nav2 for LOCALIZE and NAVIGATE (in the sim: ros2 launch stack_cups sim_nav.launch.py).
Parameters: stack_cups/params.py (CARRY), set per platform in config/sim.yaml and robot.yaml.
    ros2 launch stack_cups carry_to_stack.launch.py config:=sim
    ros2 launch stack_cups carry_to_stack.launch.py config:=sim carry_steps:=find_tape,square,align
Stop at any time: Ctrl+C, ros2 topic pub --once /stack_cups/stop std_msgs/msg/Empty, or the
robot's runstop button. With step_confirm, each step waits for /stack_cups/continue.
"""

import math
import os
import time

import numpy as np
import rclpy

from stack_cups import carry as C
from stack_cups import motion as M
from stack_cups import params
from stack_cups import tape as TP
from stack_cups.align import align_arm, odom_note
from stack_cups.head_camera import HeadCamera
from stack_cups.nav import Nav2
from stack_cups.robot import CupRobot, StopRequested, exit_process
from stack_cups.task import apply_overrides, Task

BASE_FRAME = "base_link"
GRASP_FRAME = "link_grasp_center"
EYE_FRAME = "camera_color_optical_frame"  # where the head camera looks from
GRIPPER = "joint_gripper_finger_left"
STEPS = ("localize", "navigate", "find_tape", "square", "align")
PAN_LIMITS, TILT_LIMITS = (-3.9, 1.5), (-1.4, 0.4)  # inside the head joints' ranges
CARRY_POSE_TOL = 0.2  # rad, wrist pitch and roll of the carry pose (level) within this
TAPE_RECENTER_LOOKS, TAPE_RECENTER_TOL = 3, 0.02  # FIND_TAPE: looks again, m it may move
# m: with the tape's place known from the last carry (one stack_pyramid run), blue
# farther than this from it is not the tape (robot, Dec 7: the stools behind the table,
# 1.2 x 1.1 m at 0.55-0.58 m high, 1.45 m behind, while the tape was 1.07 m ahead). The
# center of a part of the tape is at most ~0.25 m from the whole one's.
KNOWN_TAPE_TOL = 0.3
SQUARE_MAX_TURN = 0.35  # rad per SQUARE turn (Nav2 stops within 0.25 rad of its goal)


def deg(rad):
    return math.degrees(rad)


class CarryToStack(Task):
    name = "carry_to_stack"

    def __init__(self, robot):
        super().__init__(robot)
        self.phase = "START"
        self.t_start = self.t_phase = None  # (ros time, wall time)
        self.grip0 = None  # finger position holding the cup
        self.tape_at = None  # last tape center, odom xyz (to point the head at)

    def setup(self, camera=None, **overrides):
        """Read the parameters (`overrides` replace some, as stack_pyramid does) and
        use `camera`, or a new HeadCamera. The robot must be started."""
        defaults = {**params.CUP, **params.FIND_CUP, **params.CARRY}
        cfg = {k: self.param(k, v) for k, v in defaults.items()}
        self.cfg = apply_overrides(cfg, overrides)
        steps = str(self.cfg["carry_steps"]).replace(" ", "")
        self.steps = set(STEPS) if steps in ("", "all") else set(steps.split(","))
        self.camera = camera or HeadCamera(self.robot)
        # Nav2's action client only when a step uses it: stack_pyramid makes a new
        # CarryToStack for every cup, on the same node
        self.nav = Nav2(self.robot) if self.steps & {"localize", "navigate"} else None

    # ------------------------------------------------------------------ helpers
    def log(self, text):
        self.get_logger().info(text)

    def step(self, name, what):
        """True if step `name` should run; with step_confirm, wait for the operator first."""
        if name not in self.steps:
            self.log(f"[SKIP] {name} (not in carry_steps)")
            return False
        self.confirm(f"{name}: {what}")
        return True

    def set_phase(self, phase, text=""):
        now = (self.now(), time.time())
        if self.t_start is None:
            self.t_start = now
        if self.t_phase is not None and self.phase != "START" and phase != self.phase:
            self.log(f"[timing] {self.phase} took {now[0] - self.t_phase[0]:.1f} s "
                     f"(wall {now[1] - self.t_phase[1]:.1f} s)")
        self.t_phase = now
        self.phase = phase
        self.log(f"[{phase}] {text}" if text else f"[{phase}]")

    # ----------------------------------------------------------------- the cup
    def safe_stop(self):
        """Stop the base and any arm move, but keep squeezing the cup: the driver's
        /stop_the_robot also tells the gripper to hold where it is, which drops the grip
        force (seen in the sim) and could let the cup fall."""
        if self.grip0 is None:
            self.robot.safe_stop()
            return
        try:
            self.drive(0.0)
        except Exception:  # noqa: BLE001 - ROS may already be shutting down
            pass
        goal = self._goal
        if goal is not None:
            try:
                goal.cancel_goal_async()
            except Exception:  # noqa: BLE001
                pass

    def check_cup(self, where):
        """Raise if the cup fell out of the gripper or the gripper let go of it."""
        if not self.cfg["require_cup"] or self.grip0 is None:
            return
        now = self.joint_pos(GRIPPER)
        c = self.cfg
        if now is not None and C.grip_lost(self.grip0, now, c["gripper_closed"], c["held_min"],
                                           c["grip_tol"]):
            raise RuntimeError(f"lost the cup {where}: the fingers went from {self.grip0:+.3f} "
                               f"to {now:+.3f} (fully closed is {c['gripper_closed']:+.3f})")

    def cup_xy(self):
        """The held cup's center in base_link xy (the grasp point), or None."""
        T = self.lookup(BASE_FRAME, GRASP_FRAME)
        return None if T is None else T[1][:2]

    # -------------------------------------------------------------------- tape
    def measure_tape(self, check_size=True):
        """One frame's tape (tape.locate_tape). check_size: a tape of the wrong size
        (tape_length x tape_width, see tape.size_mismatch) counts as not found."""
        snap, why = self.camera.snapshot(BASE_FRAME)
        if snap is None:
            return {"why": why}
        c = self.cfg
        colour = {"hue_min": c["tape_hue_min"], "hue_max": c["tape_hue_max"],
                  "sat_min": c["tape_sat_min"], "val_min": c["tape_val_min"]}
        self.last_snap = snap
        m = TP.locate_tape(snap["img"], snap["depth"], snap["K_color"], snap["K_depth"],
                           snap["T_base"], snap["T_cd"], colour=colour,
                           size=(c["tape_length"], c["tape_width"]))
        if check_size and "tape" in m:
            why = TP.size_mismatch(m, c["tape_length"], c["tape_width"], c["tape_size_tol"])
            if why is not None:
                return {"why": why, "img": m["img"], "mask": m["mask"]}
        known, pose = getattr(self, "tape_odom", None), self.odom_pose()
        if known is not None and pose is not None and "tape" in m:
            at = M.base_to_odom(m["tape"][:2], pose)
            off = float(np.hypot(*(at - known["center"])))
            if off > KNOWN_TAPE_TOL:
                return {"why": f"blue at odom ({at[0]:+.2f}, {at[1]:+.2f}) is {off:.2f} m from "
                               f"where the last carry saw the tape", "img": m["img"],
                        "mask": m["mask"]}
        return m

    def look_at_tape(self, pan=None):
        """Point the head at the tape's last known center; before the tape is seen, at
        `pan` (default tape_head_pan) and tape_head_tilt, or with tape_search_out > 0 the
        tilt that looks at the table that far out along `pan` (carry.search_tilt)."""
        c = self.cfg
        pan = c["tape_head_pan"] if pan is None else pan
        tilt = c["tape_head_tilt"]
        eye = self.lookup(BASE_FRAME, EYE_FRAME)
        if c["tape_search_out"] > 0.0 and eye is not None:
            t = C.search_tilt(eye[1], pan, c["tape_search_out"], c["tape_search_z"])
            tilt = tilt if t is None else t
        if self.tape_at is not None and eye is not None:
            xy = M.odom_to_base(self.tape_at[:2], self.odom_pose())
            pan, tilt = C.look_at(eye[1], (xy[0], xy[1], self.tape_at[2]))
        self.move({"joint_head_pan": float(np.clip(pan, *PAN_LIMITS)),
                   "joint_head_tilt": float(np.clip(tilt, *TILT_LIMITS))})

    def tape_fresh(self, pan=None, check_size=True):
        """The tape measured while stopped, with the head on it: median center ("tape",
        base_link) and median yaw over the samples, or None. `pan`: see look_at_tape.
        check_size: use only the frames that see the whole taped area (measure_tape)."""
        self.look_at_tape(pan)
        c = self.cfg
        m = self.camera.measure_fresh(lambda: self.measure_tape(check_size), c["samples"],
                                      c["settle_s"], c["sample_dt"], c["tape_max_spread"],
                                      key="tape")
        if m is None:
            return None
        m["yaw"] = float(np.median([s["yaw"] for s in m["samples"]]))
        if "odom_point" in m:
            self.tape_at = np.array(m["odom_point"], dtype=float)
        return m

    def save_last_snap(self):
        """Keep the last camera frame looked at for the tape (color, depth, intrinsics,
        TF, head joints, odometry) in ~/stack_cups_logs/tape_misses/, to replay the
        detection offline (tape.locate_tape)."""
        snap = getattr(self, "last_snap", None)
        if snap is None:
            return
        try:
            out = os.path.expanduser("~/stack_cups_logs/tape_misses")
            os.makedirs(out, exist_ok=True)
            path = os.path.join(out, time.strftime("%Y%m%d-%H%M%S") + ".npz")
            head = [self.joint_pos(j) for j in ("joint_head_pan", "joint_head_tilt")]
            np.savez_compressed(
                path, img=snap["img"], depth=snap["depth"], K_color=np.asarray(snap["K_color"]),
                K_depth=np.asarray(snap["K_depth"]), R_base=snap["T_base"][0],
                t_base=snap["T_base"][1], R_cd=snap["T_cd"][0], t_cd=snap["T_cd"][1],
                head=np.array([np.nan if v is None else v for v in head]),
                odom=np.array(self.odom_pose() or (np.nan,) * 3))
            self.log(f"[FAILED] the last tape frame is in {path}")
        except Exception as e:  # noqa: BLE001 - never hide the failure itself
            self.log(f"[FAILED] could not save the last tape frame: {e}")

    def remember_tape(self, m):
        """Keep the taped area in odom on the robot (Task.ROBOT_ATTRS) for the next cup's
        find_cup, unless the look was bigger than the tape (other blue joined to it)."""
        c = self.cfg
        if "pose" not in m or TP.oversize(m, c["tape_length"], c["tape_width"],
                                          c["tape_size_tol"]):
            return
        corners = M.poly_to_odom(m["corners"], m["pose"])
        self.tape_odom = {"corners": corners, "center": corners.mean(axis=0),
                          "z": float(m["tape"][2])}

    def describe(self, m, offs):
        t = m["tape"]
        return (f"tape center at base ({t[0]:+.3f}, {t[1]:+.3f}, {t[2]:.3f}) m, "
                f"{(t[0] - offs['x']) * 100:+.1f} cm from the cup's line; its edge "
                f"{deg(m['yaw']):+.1f} deg from the base; area {m['length']:.2f} x "
                f"{m['width']:.2f} m{odom_note(m, 'tape')}")

    # ------------------------------------------------------------------- phases
    def wait_for_data(self):
        self.set_phase("START", "waiting for camera, TF, odometry and joint states ...")
        t0, w0 = self.now(), time.time()
        while rclpy.ok():
            missing = self.camera.missing(BASE_FRAME)
            if self.odom_pose() is None:
                missing.append(f"odometry on {self.odom_topic}")
            if self.joint_pos(GRIPPER) is None:
                missing.append("joint states")
            if self.lookup(BASE_FRAME, GRASP_FRAME) is None:
                missing.append(f"TF {GRASP_FRAME}")
            if not missing:
                break
            if self.now() - t0 > 30 or time.time() - w0 > 120:
                raise RuntimeError(f"no {', '.join(missing)} after 30 s - was the sim launched "
                                   "with its head camera (ros2 launch stack_cups sim.launch.py)?")
            time.sleep(0.2)
        grip = self.wait_joint_still(GRIPPER, still_m=0.002, window_s=0.3)
        closed = self.cfg["gripper_closed"]
        if not self.cfg["require_cup"]:
            self.log(f"[START] not checking for a cup (require_cup false); fingers at {grip:+.3f}")
            return
        if not C.is_holding(grip, closed, self.cfg["held_min"]):
            raise RuntimeError(f"no cup in the gripper (fingers at {grip:+.3f}, fully closed is "
                               f"{closed:+.3f}). Task 1 picks one up; in the sim run "
                               "sim/handoff_cup.py first")
        self.grip0 = grip
        xy = self.cup_xy()
        self.log(f"[START] holding a cup: fingers at {grip:+.3f}; the cup is at base "
                 f"({xy[0]:+.3f}, {xy[1]:+.3f})")
        self.check_carry_pose()

    def check_carry_pose(self):
        """Raise unless the wrist is level and about straight, as task 1 leaves it. The
        steps that line the cup up (SQUARE's reach check, ALIGN) measure where the cup is
        from that pose. On the real robot the wrist drooped to pitch -1.38 during a runstop
        between the tasks; the hanging cup then read 0.24 m closer to the base, and SQUARE
        sidestepped 20 cm for nothing."""
        if not self.steps & {"find_tape", "square", "align"}:
            return
        pitch, roll, yaw = (self.joint_pos(j) for j in
                            ("joint_wrist_pitch", "joint_wrist_roll", "joint_wrist_yaw"))
        if None in (pitch, roll, yaw):
            return  # a robot without a dex wrist: nothing to check
        if abs(pitch) > CARRY_POSE_TOL or abs(roll) > CARRY_POSE_TOL \
                or abs(yaw) > self.cfg["max_yaw"]:
            raise RuntimeError(
                f"the wrist is not in task 1's carry pose (pitch {pitch:+.2f}, roll {roll:+.2f}, "
                f"yaw {yaw:+.2f} rad; it should be level and straight). It droops while the "
                f"robot is runstopped: level it again (README: carrying a cup) or rerun task 1")

    def localize(self):
        # Nav2's planner only finishes starting once AMCL has a pose (its costmap waits for
        # map -> base_link), so this must not wait for the rest of Nav2 first
        self.set_phase("LOCALIZE", "making sure AMCL knows where the robot is")
        pose, given = self.nav.localize(self.cfg["start_pose"])
        how = (f"gave AMCL start_pose {list(self.cfg['start_pose'])} + odometry"
               if given else "AMCL already had a pose")
        self.log(f"[LOCALIZE] {how}; robot at map ({pose[0]:+.3f}, {pose[1]:+.3f}, "
                 f"{deg(pose[2]):+.1f} deg)")

    def navigate(self):
        c = self.cfg
        goal = [float(v) for v in c["stacking_pose"]]
        if not c["poses_checked"]:
            raise RuntimeError("stacking_pose is not measured on this map: measure it, then "
                               "set poses_checked:=true (config/robot.yaml)")
        self.set_phase("NAVIGATE", f"Nav2 to the stacking area at map {goal}")
        if self.nav.map_pose() is None:
            raise RuntimeError("AMCL has no pose: run the localize step first")
        if not self.nav.wait_ready(60.0):
            raise RuntimeError("Nav2 is not accepting goals (in the sim: ros2 launch "
                               "stack_cups sim_nav.launch.py)")
        cup = self.cup_xy() if self.cfg["require_cup"] else None
        if cup is not None:
            outline = C.carry_outline(c["robot_radius"], cup, c["cup_rim_diameter"] / 2.0,
                                      c["carry_margin"])
            if self.nav.set_outline(outline):
                self.log(f"[NAVIGATE] Nav2's outline now includes the arm and the cup "
                         f"(out to y={min(y for _, y in outline):+.2f} m)")
            else:
                self.get_logger().warn("Nav2's costmaps did not confirm the carry outline")
        try:
            self.nav.go_to(goal, c["nav_timeout"], check=lambda: self.check_cup("while driving"),
                           name="the stacking area")
        finally:
            if cup is not None:
                try:  # back to the stowed outline for whoever uses Nav2 next
                    self.nav.set_outline(C.circle(0.0, 0.0, c["robot_radius"]), check_s=1.0)
                except Exception:  # noqa: BLE001 - e.g. a stop: it was published anyway
                    pass
        pose = self.nav.map_pose()
        if pose is not None:
            off = math.hypot(pose[0] - goal[0], pose[1] - goal[1])
            self.log(f"[NAVIGATE] arrived: map ({pose[0]:+.3f}, {pose[1]:+.3f}, "
                     f"{deg(pose[2]):+.1f} deg), {off * 100:.0f} cm from the goal")
        self.check_cup("after driving")

    def find_tape(self, offs):
        """Look at tape_head_pan, then at each of tape_search_pans until the tape is in
        view (from task 1's spot on the same table it may be ahead or behind)."""
        self.set_phase("FIND_TAPE", "pointing the head at the stacking area")
        pans = [float(self.cfg["tape_head_pan"])] + [float(p) for p in self.cfg["tape_search_pans"]]
        m = None
        known = getattr(self, "tape_odom", None)
        if known is not None:
            m = self.look_where_tape_was(known, offs)
        for i, pan in enumerate(pans if m is None else []):
            if i:
                self.log(f"[FIND_TAPE] no tape in view at head pan {pans[i - 1]:+.2f} "
                         f"({self.camera.last_miss}); looking at {pan:+.2f}")
            m = self.tape_fresh(pan, check_size=False)  # only to aim the head: any part will do
            if m is not None:
                break
        if m is None:
            raise RuntimeError(f"no tape found at head pans "
                               f"{', '.join(f'{p:+.2f}' for p in pans)}: {self.camera.last_miss}")
        m, settled, whole = self.settle_on_tape(m)
        c = self.cfg
        dx = float(m["tape"][0] - offs["x"])
        far = c["tape_far_x"] > 0.0 and abs(dx) > c["tape_far_x"]
        if far or (not settled and c["tape_far_x"] > 0.0 and abs(dx) > c["tape_near_x"]):
            if not whole and c["tape_length"] > 0.0:
                # only the first look, which may be anything blue: do not drive on it
                # (robot, Dec 7: the stools behind the table, then a 1 m drive away from
                # the tape)
                raise RuntimeError(f"no whole view of the tape to drive toward: "
                                   f"{self.camera.last_miss}")
            # From far along the table the tape is seen at a low angle and in part: on the
            # robot, from 1.24 m, SQUARE read -9.2 then +9.9 deg and lost the tape
            dist = dx - math.copysign(c["tape_near_x"], dx)
            why = "it is far along the table" if far else "its center kept moving"
            self.log(f"[FIND_TAPE] the tape is {dx * 100:+.0f} cm from the cup's line and "
                     f"{why}: driving {dist * 100:+.0f} cm toward it first")
            moved = self.drive_by(dist, v_max=c["v_max"], v_min=c["v_min"], decel=c["decel"],
                                  tol=c["drive_tol"])
            self.log(f"[FIND_TAPE] drove {moved * 100:+.1f} cm")
            self.check_cup("while driving toward the tape")
            m = self.tape_fresh(check_size=False)
            if m is None:
                raise RuntimeError(f"lost the tape after driving toward it: "
                                   f"{self.camera.last_miss}")
            m, settled, _ = self.settle_on_tape(m)
        if not settled:
            if c["tape_length"] > 0.0:
                raise RuntimeError(f"no steady view of the whole tape after "
                                   f"{TAPE_RECENTER_LOOKS} looks: {self.camera.last_miss}")
            self.log("[FIND_TAPE] the center was still moving; using the last look")
        self.log(f"[FIND_TAPE] {self.describe(m, offs)}")
        return m

    def look_where_tape_was(self, known, offs):
        """With the tape's place known from the last carry (odom, one stack_pyramid run):
        drive to tape_near_x from it if it is farther than tape_far_x (by odometry, before
        looking: from 1.07 m only one strip of it was in view), then point the head at it
        and look. Returns the look, or None (then FIND_TAPE searches by head pan)."""
        c = self.cfg
        pose = self.odom_pose()
        if pose is None:
            return None
        center = known["center"]
        dx = float(M.odom_to_base(center, pose)[0] - offs["x"])
        self.log(f"[FIND_TAPE] the last carry left the tape at odom ({center[0]:+.2f}, "
                 f"{center[1]:+.2f}): {dx * 100:+.0f} cm from the cup's line")
        if c["tape_far_x"] > 0.0 and abs(dx) > c["tape_far_x"]:
            dist = dx - math.copysign(c["tape_near_x"], dx)
            self.log(f"[FIND_TAPE] driving {dist * 100:+.0f} cm toward it before looking")
            moved = self.drive_by(dist, v_max=c["v_max"], v_min=c["v_min"], decel=c["decel"],
                                  tol=c["drive_tol"])
            self.log(f"[FIND_TAPE] drove {moved * 100:+.1f} cm")
            self.check_cup("while driving toward the tape")
        self.tape_at = np.array([center[0], center[1], known["z"]])
        m = self.tape_fresh(check_size=False)
        if m is None:
            self.log(f"[FIND_TAPE] not there ({self.camera.last_miss}); searching by head pan")
            self.tape_at = None
        return m

    def settle_on_tape(self, m):
        """Look again with the head on the tape's center until two looks agree, using only
        looks at the whole taped area (tape_length x tape_width). Returns the last whole
        look (or m if there was none), whether two looks agreed and whether there was a
        whole look.

        A tape near the edge of the view is seen only in part (on the robot: 0.14 x 0.28 m
        of a 0.40 x 0.26 m area, its edge read 34 deg off), and its center moves as more of
        it comes into view."""
        last, whole = m, False
        for _ in range(TAPE_RECENTER_LOOKS):
            again = self.tape_fresh()
            if again is None:
                self.log(f"[FIND_TAPE] no whole view of the tape ({self.camera.last_miss}); "
                         f"looking again")
                continue
            moved = float(np.hypot(*(np.asarray(again["tape"][:2])
                                     - np.asarray(last["tape"][:2]))))
            last, whole = again, True
            if moved < TAPE_RECENTER_TOL:
                return last, True, True
            self.log(f"[FIND_TAPE] the center moved {moved * 100:.1f} cm with the head on it "
                     f"(area {again['length']:.2f} x {again['width']:.2f} m); looking again")
        return last, False, whole

    def square(self, m, offs):
        self.set_phase("SQUARE", "turning parallel to the tape's edge")
        c = self.cfg
        tries = int(c["tape_square_tries"])
        for turns in range(tries + 1):
            yaw = m["yaw"]
            t = m["tape"]
            self.log(f"[SQUARE] the tape's edge is {deg(yaw):+.1f} deg from the base "
                     f"({turns} turns so far); area {m['length']:.2f} x {m['width']:.2f} m, "
                     f"center at base ({t[0]:+.3f}, {t[1]:+.3f}) m")
            if abs(yaw) < c["tape_square_tol"]:
                return m
            if turns == tries:
                break
            # At most SQUARE_MAX_TURN at a time: a reading from a partial view of the tape can
            # be far off (34 deg on the robot), and the next look corrects it
            turn = float(np.clip(yaw, -SQUARE_MAX_TURN, SQUARE_MAX_TURN))
            turned = self.turn_by(turn, w_max=c["w_max"], w_min=c["w_min"], decel=c["w_decel"],
                                  tol=c["tape_square_tol"] / 4.0)
            self.log(f"[SQUARE] turn {turns + 1}: asked {deg(turn):+.1f} deg, odometry says "
                     f"{deg(turned):+.1f} deg")
            self.check_cup("while turning")
            m = self.tape_fresh()
            if m is None:
                raise RuntimeError(f"lost the tape while squaring up: {self.camera.last_miss}")
        raise RuntimeError(f"still {deg(m['yaw']):+.1f} deg off the tape's edge after "
                           f"{tries} turns")

    def sidestep(self, dist):
        """Move the base `dist` meters toward its arm side (-y; negative: away from it)
        and keep its heading: a differential-drive base cannot move sideways, so turn 90
        degrees, drive, and turn back. The cup swings through a quarter circle behind the
        base on the arm side."""
        c = self.cfg
        turn = dict(w_max=c["w_max"], w_min=c["w_min"], decel=c["w_decel"],
                    tol=c["tape_square_tol"] / 4.0)
        heading = self.odom_pose()[2]
        self.turn_by(-math.pi / 2.0, **turn)
        self.check_cup("while turning")
        moved = self.drive_by(dist, v_max=c["v_max"], v_min=c["v_min"], decel=c["decel"],
                              tol=c["drive_tol"])
        self.check_cup("while sidestepping")
        self.turn_by(C.wrap(heading - self.odom_pose()[2]), **turn)
        self.check_cup("while turning")
        return moved

    def fix_reach(self, m, offs):
        """Sidestep if the tape's center is not about reach_target of arm extension away.
        Returns the tape measured afterwards (or m) and whether the base moved."""
        c = self.cfg
        ext = C.reach_for(m["tape"][1], offs["c"])
        off = ext - c["reach_target"]
        if abs(off) <= c["reach_tol"]:
            return m, False
        self.log(f"[SQUARE] the tape's center needs {ext:.2f} m of arm extension (want "
                 f"{c['reach_target']:.2f} +/- {c['reach_tol']:.2f}): sidestepping "
                 f"{off * 100:+.0f} cm")
        moved = self.sidestep(off)
        self.log(f"[SQUARE] sidestepped {moved * 100:+.1f} cm")
        m = self.tape_fresh()
        if m is None:
            raise RuntimeError(f"lost the tape after sidestepping: {self.camera.last_miss}")
        return m, True

    def check_reach(self, m, offs):
        """The arm extension the taped area's center needs; raises if it is out of reach."""
        ext = C.reach_for(m["tape"][1], offs["c"])
        if not 0.0 <= ext <= self.cfg["max_reach"]:
            raise RuntimeError(f"the tape's center is {-m['tape'][1]:.2f} m out on the arm side: "
                               f"the arm would need {ext:+.2f} m of extension "
                               f"(0 to {self.cfg['max_reach']:.2f})")
        return ext

    def align(self, offs):
        """Returns the grasp offsets after aligning (they change when the wrist turns)."""
        self.set_phase("ALIGN", "driving along the table until the cup lines up with the "
                                "tape's center")
        # Like find_cup: the base gets within the wrist yaw's reach and the wrist covers the
        # last few cm. Base drives alone did not settle: at the sim's full base speed, short
        # drives ended 1-3 cm from their target and 3 drives were not enough (2 of 2 runs).
        # The wrist turns about a vertical axis, so the cup stays upright.
        yaw = self.joint_pos("joint_wrist_yaw")
        if self.cfg["use_wrist_yaw"] and (yaw is None or abs(yaw) > self.cfg["max_yaw"]):
            # e.g. a stowed arm (wrist tucked at ~3 rad): the turn would swing the gripper out
            raise RuntimeError(f"the wrist yaw is {yaw}, not straight: ALIGN expects task 1's "
                               f"carry pose (wrist within max_yaw "
                               f"{self.cfg['max_yaw']:.2f} rad of straight)")
        # Any view of the tape: the held cup hides part of it as the arm lines up
        return align_arm(self, lambda: self.tape_fresh(check_size=False), offs, self.cfg,
                         key="tape", why_lost=lambda: self.camera.last_miss)

    def run(self):
        """Returns True on DONE."""
        try:
            unknown = self.steps - set(STEPS)
            if unknown:
                raise RuntimeError(f"unknown carry_steps {sorted(unknown)}: use all, or some "
                                   f"of {','.join(STEPS)}")
            self.wait_for_data()
            self.enter_navigation_mode()
            if self.step("localize", "give AMCL the robot's pose if it has none"):
                self.localize()
            if self.step("navigate", "drive to the stacking area with Nav2"):
                self.navigate()
            offs = self.arm_offsets(BASE_FRAME, GRASP_FRAME)
            if offs is None:
                raise RuntimeError(f"could not read {GRASP_FRAME} from TF")
            m = None
            if self.step("find_tape", "point the head at the stacking area and find the tape"):
                m = self.find_tape(offs)
            if self.step("square", "turn in place until the base is parallel to the tape, "
                                   "and sidestep if the tape is not at a comfortable reach"):
                m = self.square(m or self.find_tape(offs), offs)
                m, moved = self.fix_reach(m, offs)
                if moved:
                    m = self.square(m, offs)
            if self.step("align", "drive along the table until the cup lines up with the "
                                  "tape's center"):
                self.check_reach(m or self.find_tape(offs), offs)
                offs = self.align(offs)
            if self.steps & {"find_tape", "square", "align"}:
                m = self.tape_fresh(check_size=False)
                if m is None:
                    raise RuntimeError(f"lost the tape at the end: {self.camera.last_miss}")
                ext = self.check_reach(m, offs)
                self.check_cup("at the end")
                self.remember_tape(m)
                self.log(f"[FINAL] {self.describe(m, offs)}; the center is {ext:.3f} m of "
                         f"arm extension away")
                dx = m["tape"][0] - offs["x"]
                self.set_phase("DONE", f"parked: the cup is {dx * 100:+.1f} cm from the tape "
                                       f"center's line, the base {deg(m['yaw']):+.1f} deg "
                                       f"from the tape's edge")
            else:
                self.set_phase("DONE", f"ran {','.join(s for s in STEPS if s in self.steps)}")
            return True
        except StopRequested as e:
            self.safe_stop()
            self.set_phase("STOPPED", str(e))
        except Exception as e:  # noqa: BLE001 - report any failure and stop safely
            self.safe_stop()
            self.set_phase("FAILED", str(e))
            self.save_last_snap()
        finally:
            if self.t_start is not None:
                self.log(f"[timing] total {self.now() - self.t_start[0]:.1f} s "
                         f"(wall {time.time() - self.t_start[1]:.1f} s)")
        return False


def main():
    robot = CupRobot()
    node = CarryToStack(robot)
    done = False
    try:
        robot.start(node.name)
        node.setup()
        done = node.run()
    except KeyboardInterrupt:
        if hasattr(robot, "cmd_vel_pub"):
            node.get_logger().error("STOP: Ctrl+C")
            node.safe_stop()  # ROS is still up here (see CupRobot.start)
    finally:
        if hasattr(robot, "cmd_vel_pub"):
            robot.drive(0.0)
    exit_process(0 if done else 1)


if __name__ == "__main__":
    main()
