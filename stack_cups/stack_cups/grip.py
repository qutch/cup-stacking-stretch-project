"""Contact detection for a continuous gripper close (no ROS, so it is easy to test).

CupRobot.close_gripper with a speed sends one goal toward `closed` and feeds every new
joint_states sample (time, finger position, effort) to a CloseWatch, which says when the
fingers touched something (or reached `closed`). The step-by-step close (one small move
and a 0.2 s wait per 0.025 finger units, ~0.75 s a step on the real robot) spent ~5 s per
grasp closing on air; closing continuously at gripper_close_speed takes ~1.5 s.

Contact is, as in the step-by-step close:
  - the effort pushed more than `effort_rise` past what it read while the fingers closed
    on air: more negative, the way the robot's effort goes when the fingers press on
    something (held cups read -10 to -18). The reference is the median over the first
    `ref_samples` samples with effort after the fingers moved `start_move`, and it follows
    the effort down whenever the last `ref_samples` read less pushing than it: the motor's
    start-up surge can last into those first samples (robot: -11.7, then -3.4 on air). A
    single Solo cup gives way, so the fingers never stop on it: only the effort shows the
    touch;
  - or |effort| passed `max_effort`;
  - or the fingers stalled: moved less than `stall_m` over `stall_s` while still more than
    `arrive_tol` short of `closed` (the sim reports no effort: then this is the only way).
    arrive_tol: the real driver ends a gripper goal 0.015 short (acceptable_joint_error).
A touch less than `min_open` short of `closed` is the fingertips meeting: not a cup.

While moving, the effort shows a touch a few samples late, and the fingers stop ~0.02
past where it was decided (robot, 0.15/s: decided at +0.052, stopped at +0.030 on a cup
the steps touched at +0.07). So each result also has "touch": where the effort first
pushed more than `onset` x effort_rise. Hold from there, not from where it was decided:
squeezing from +0.052 crushed the cup, its effort fell back to what it reads on air and
the grasp check let go of it.
"""

import numpy as np


class CloseWatch:
    def __init__(self, closed, effort_rise=0.0, max_effort=0.0, min_open=0.0,
                 start_move=0.03, ref_samples=4, stall_s=0.15, stall_m=0.002,
                 arrive_tol=0.02, onset=0.25):
        self.closed = float(closed)
        self.effort_rise = float(effort_rise)
        self.max_effort = float(max_effort)
        self.min_open = float(min_open)
        self.start_move = float(start_move)
        self.ref_samples = int(ref_samples)
        self.stall_s = float(stall_s)
        self.stall_m = float(stall_m)
        self.arrive_tol = float(arrive_tol)
        self.onset = float(onset)
        self.samples = []  # (t, position, effort)
        self.start = None  # first position
        self.moving_since = None  # index of the first sample after the fingers moved
        self.ref_efforts = []
        self.reference = None  # free-close effort (None until ref_samples are in)

    def free_effort(self):
        """The free-close effort: the reference, or the median of what it has so far (None
        without any)."""
        if self.reference is not None:
            return self.reference
        return float(np.median(self.ref_efforts)) if self.ref_efforts else None

    def push(self, effort):
        """How much more the fingers press than on air (> 0: pressing), or None."""
        if effort is None or self.reference is None:
            return None
        return self.reference - float(effort)

    def _follow(self):
        """The reference follows the effort down after a start-up surge (see the module
        doc): the median of the last ref_samples, if it presses less than the reference."""
        recent = [e for _, _, e in self.samples[-self.ref_samples:] if e is not None]
        if len(recent) == self.ref_samples:
            self.reference = max(self.reference, float(np.median(recent)))

    def touch_pos(self):
        """Where the effort first pushed past onset x effort_rise, in the run of such
        samples that ends at the newest one; the newest position if there is none."""
        pos = self.samples[-1][1]
        if self.reference is None or self.effort_rise <= 0.0:
            return pos
        for _, p, e in reversed(self.samples):
            if e is None or self.push(e) <= self.onset * self.effort_rise:
                break
            pos = p
        return pos

    def trace(self):
        """Every sample as position/effort, for the log (to tune effort_rise)."""
        return " ".join(f"{p:+.3f}/{'-' if e is None else f'{e:+.1f}'}"
                        for _, p, e in self.samples)

    def add(self, t, pos, effort):
        """Feed one sample; returns None while closing goes on, else a dict: contact
        (bool), why, pos (where it was decided), t, effort (at that sample)."""
        if pos is None:
            return None
        pos = float(pos)
        self.samples.append((float(t), pos, effort))
        if self.start is None:
            self.start = pos
        if self.moving_since is None and self.start - pos >= self.start_move:
            self.moving_since = len(self.samples) - 1
        if (self.moving_since is not None and effort is not None and self.reference is None):
            self.ref_efforts.append(float(effort))
            if len(self.ref_efforts) >= self.ref_samples:
                self.reference = float(np.median(self.ref_efforts))
        elif self.reference is not None:
            self._follow()
        if pos - self.closed <= self.arrive_tol:
            return self._result(False, "reached closed", t, pos, effort)
        if effort is not None and self.max_effort > 0.0 and abs(effort) > self.max_effort:
            return self._touch(f"|effort| {abs(effort):.1f} over {self.max_effort:.1f}", t, pos,
                               effort)
        push = self.push(effort)
        if push is not None and self.effort_rise > 0.0 and push > self.effort_rise:
            return self._touch(f"effort {effort:+.1f}, {push:.1f} past the free close "
                               f"{self.reference:+.1f}", t, pos, effort)
        if self.moving_since is not None and self._stalled(t):
            return self._touch(f"stalled (moved under {self.stall_m * 1000:.0f} "
                               f"thousandths in {self.stall_s:.2f} s)", t, pos, effort)
        return None

    def finish(self, t, pos, effort, why="the goal ended"):
        """The goal ended (or timed out) before add() decided: short of `closed`, the
        fingers stopped on something."""
        if pos is None:
            pos = self.samples[-1][1] if self.samples else self.closed
        if pos - self.closed <= self.arrive_tol:
            return self._result(False, "reached closed", t, pos, effort)
        if self.moving_since is None:
            # never moved: nothing was closed on (a goal that did nothing), not a cup
            return self._result(False, f"the fingers did not move ({why})", t, pos, effort)
        return self._touch(why, t, pos, effort)

    def _stalled(self, t):
        old = [p for ts, p, _ in self.samples if t - ts >= self.stall_s]
        if not old:
            return False
        # the newest sample at least stall_s old, against every sample since
        since = [p for ts, p, _ in self.samples if ts >= t - self.stall_s]
        return old[-1] - min(since) < self.stall_m

    def _touch(self, why, t, pos, effort):
        if pos - self.closed < self.min_open:
            return self._result(False, f"fingertips met ({why})", t, pos, effort)
        touch = self.touch_pos() if self.samples and self.samples[-1][1] == pos else pos
        return self._result(True, why, t, pos, effort, touch)

    @staticmethod
    def _result(contact, why, t, pos, effort, touch=None):
        return {"contact": contact, "why": why, "pos": float(pos), "t": float(t),
                "effort": effort, "touch": float(pos if touch is None else touch)}

    def rate(self):
        """Samples per second so far (0 with fewer than 2)."""
        if len(self.samples) < 2:
            return 0.0
        span = self.samples[-1][0] - self.samples[0][0]
        return (len(self.samples) - 1) / span if span > 0 else 0.0
