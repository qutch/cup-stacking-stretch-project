"""grip.CloseWatch: contact detection for the continuous gripper close (no ROS).

The traces are like the real robot's (stretch-re2-2204): fully open the fingers read about
+0.243; closing on air the effort reads -1.7 to -3.7; on a Solo cup it rose to -6.8 and
then -13.5 between +0.094 and +0.07; gripper_effort_rise 8.0, gripper_closed -0.1.
"""

import pytest

from stack_cups.grip import CloseWatch, hold_position

CLOSED = -0.1
DT = 1 / 30  # s between joint_states samples
SPEED = 0.15  # finger units / s


def watch(**kw):
    return CloseWatch(CLOSED, **dict({"effort_rise": 8.0, "min_open": 0.05}, **kw))


def closing(start=0.243, still=3, speed=SPEED, until=None):
    """(t, position) of a close from `start`: `still` samples before the fingers move."""
    t, pos = 0.0, start
    for i in range(400):
        yield t, pos
        t += DT
        if i >= still - 1:
            pos -= speed * DT
        if until is not None and pos <= until:
            pos = until


def feed(w, samples):
    """Feed (t, pos, effort) samples; (index, result) of the first decision or (None,
    None)."""
    for i, (t, pos, effort) in enumerate(samples):
        out = w.add(t, pos, effort)
        if out is not None:
            return i, out
    return None, None


def free_effort(i):
    return (-1.7, -3.7, -2.6, -2.9, -3.1, -2.2)[i % 6]


def cup_close(touch_at=0.094):
    """A close onto a Solo cup that gives way: the fingers keep moving, the effort rises
    past touch_at: -6.8, then -13.5."""
    out = []
    for i, (t, pos) in enumerate(closing()):
        if pos > touch_at:
            effort = free_effort(i)
        elif pos > touch_at - 0.01:
            effort = -6.8
        else:
            effort = -13.5
        out.append((t, pos, effort))
    return out


def test_an_effort_rise_on_a_cup_is_contact_at_the_first_sample_past_effort_rise():
    samples = cup_close()
    i, out = feed(watch(), samples)
    first_big = next(k for k, s in enumerate(samples) if s[2] == -13.5)
    assert i == first_big
    assert out["contact"] is True
    assert out["pos"] == pytest.approx(samples[first_big][1])
    assert 0.07 <= out["pos"] <= 0.094
    assert "effort" in out["why"]


def test_effort_noise_under_effort_rise_closes_to_closed_without_contact():
    samples = [(t, p, free_effort(i) * 2.0) for i, (t, p) in enumerate(closing())]
    i, out = feed(watch(), samples)
    assert out["contact"] is False and out["why"] == "reached closed"
    assert out["pos"] == pytest.approx(CLOSED, abs=0.021)


def test_no_effort_reported_a_stall_short_of_closed_is_contact():
    # the sim: no effort; the fingers stop on a cup at +0.20
    samples = [(t, p, None) for t, p in closing(until=0.20)]
    i, out = feed(watch(), samples)
    assert out["contact"] is True and "stalled" in out["why"]
    assert out["pos"] == pytest.approx(0.20)
    stopped = next(k for k, s in enumerate(samples) if s[1] == 0.20)
    assert stopped < i <= stopped + int(0.15 / DT) + 2


def test_fingertips_meeting_near_closed_is_not_contact():
    # the fingertips meet at -0.08 (0.02 short of closed, under min_open) and the effort jumps
    samples = []
    for i, (t, p) in enumerate(closing(until=-0.08)):
        samples.append((t, p, -30.0 if p <= -0.08 else free_effort(i)))
    i, out = feed(watch(), samples)
    assert out["contact"] is False and "fingertips met" in out["why"]
    assert out["pos"] == pytest.approx(-0.08)


def test_reaching_closed_is_not_contact():
    samples = [(t, p, None) for t, p in closing(until=CLOSED)]
    i, out = feed(watch(), samples)
    assert out["contact"] is False and out["why"] == "reached closed"


def test_start_up_samples_are_not_in_the_free_close_reference():
    # start-up (before the fingers moved start_move): -20, as if the motor strained to start;
    # in the reference, the cup's -13.5 would be within effort_rise of it and missed
    samples = []
    for i, (t, p) in enumerate(closing(still=10)):
        effort = -20.0 if 0.243 - p < 0.03 else (-13.5 if p < 0.094 else free_effort(i))
        samples.append((t, p, effort))
    w = watch()
    i, out = feed(w, samples)
    assert -3.7 <= w.reference <= -1.7
    assert out["contact"] is True and 0.07 <= out["pos"] < 0.094


def test_max_effort_alone_is_contact():
    samples = cup_close()
    i, out = feed(watch(effort_rise=0.0, max_effort=10.0), samples)
    assert out["contact"] is True and samples[i][2] == -13.5


def test_finish_short_of_closed_is_contact_and_near_closed_is_not():
    w = watch()
    w.add(0.0, 0.243, None)
    assert w.finish(1.0, 0.243, None)["contact"] is False  # never moved
    w.add(0.5, 0.15, None)
    assert w.finish(1.0, 0.15, None, "the goal ended")["contact"] is True
    assert w.finish(1.0, -0.095, None)["why"] == "reached closed"
    assert w.finish(1.0, -0.06, None)["contact"] is False


def test_rate_and_free_effort():
    w = watch()
    assert w.rate() == 0.0 and w.free_effort() is None
    for i, (t, p) in enumerate(closing()):
        if i == 31:
            break
        w.add(t, p, free_effort(i))
    assert w.rate() == pytest.approx(30.0)
    assert -3.7 <= w.free_effort() <= -1.7


def test_the_effort_settling_after_a_start_up_surge_is_not_contact():
    # Robot, attempt 2 of cup 1: the surge lasted into the reference (-11.7), the effort
    # then settled to -3.4 on air, and |-3.4 - -11.7| > 8 counted as a touch at +0.187: it
    # held well short of the cup. Settling is pressing less, not more.
    samples = []
    for i, (t, p) in enumerate(closing()):
        travel = 0.243 - p
        effort = -11.7 if travel < 0.06 else (-13.5 if p < 0.08 else free_effort(i))
        samples.append((t, p, effort))
    w = watch()
    i, out = feed(w, samples)
    assert out["contact"] is True and out["pos"] < 0.08
    assert -3.7 <= w.free_effort() <= -1.7  # the grasp check compares the hold with it


def test_an_effort_that_presses_less_is_never_contact():
    samples = [(t, p, -2.9 if 0.243 - p < 0.1 else +9.0) for t, p in closing()]
    i, out = feed(watch(), samples)
    assert out["contact"] is False and out["why"] == "reached closed"


@pytest.mark.parametrize("decided,stopped,hold", [
    (0.072, 0.059, 0.052),  # robot attempts (0.1/s, Dec 7): held 0.153, 0.079, 0.121
    (0.059, 0.047, 0.039),  # before, from "where the effort first rose": the fingers
    (0.081, 0.067, 0.061),  # opened off the cup and it fell or hung loose
])
def test_the_hold_squeezes_from_the_decided_touch_and_never_opens_the_fingers(
        decided, stopped, hold):
    assert hold_position(decided, stopped, 0.02, CLOSED) == pytest.approx(hold)
    assert hold_position(decided, stopped, 0.02, CLOSED) <= stopped


def test_the_hold_stays_where_the_fingers_stopped_if_they_went_past_the_squeeze():
    assert hold_position(0.07, 0.03, 0.02, CLOSED) == pytest.approx(0.03)
    assert hold_position(-0.05, -0.09, 0.08, CLOSED) == pytest.approx(CLOSED)


def test_trace_lists_every_sample():
    w = watch()
    w.add(0.0, 0.243, -2.0)
    w.add(DT, 0.238, None)
    assert w.trace() == "+0.243/-2.0 +0.238/-"
