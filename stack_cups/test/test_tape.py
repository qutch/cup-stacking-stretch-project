"""Unit tests for tape.py (roadmap 2.1): finding the blue-taped stacking area on synthetic
color + depth images with a known answer.

The synthetic scene: a camera 1.3 m up, looking to the robot's right (base_link -y, where
the arm reaches) and tilted down, sees a table top with a rectangle of blue tape on it.
Depth is rendered by ray casting, so the true center and direction are known exactly.
"""

import math

import numpy as np
import pytest

from stack_cups import perception as P
from stack_cups import tape as T

W, H = 424, 240
K = [300.0, 0.0, W / 2, 0.0, 300.0, H / 2, 0.0, 0.0, 1.0]
CAM_T = np.array([0.0, 0.0, 1.3])
TABLE_Z = 0.74
AREA = {"x": 0.05, "y": -0.75, "yaw": 0.0, "length": 0.48, "width": 0.30, "strip": 0.025}
ORANGE, BLUE = (60, 150, 230), (230, 89, 26)  # BGR: the sim's table and tape


def camera_rotation(pan=-math.pi / 2, tilt=math.radians(40)):
    """Optical (x right, y down, z forward) -> base_link: looking along `pan` (0 = +x,
    -pi/2 = -y), tilted down by `tilt`."""
    look = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    c, s = math.cos(tilt), math.sin(tilt)
    pitch_down = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    cp, sp = math.cos(pan), math.sin(pan)
    turn = np.array([[cp, -sp, 0.0], [sp, cp, 0.0], [0.0, 0.0, 1.0]])
    return turn @ pitch_down @ look


def render(area=AREA, pan=-math.pi / 2, tilt=math.radians(40), occluder=None, person=None,
           note=None, line=None):
    """(bgr image, depth in meters, R, t). occluder: (u0, u1) image columns covered by
    something red 0.3 m in front of the camera (like the cup in the gripper). person:
    (y, x0, x1, z0, z1), an upright blue panel facing the robot behind the table (a dark
    blue jacket). note: (x0, x1, y0, y1), a small filled blue square on the table. line:
    (x0, x1, y, width), a thin blue line along x on the table (its edge banding)."""
    R = camera_rotation(pan, tilt)
    fx, fy, cx, cy = K[0], K[4], K[2], K[5]
    vs, us = np.mgrid[0:H, 0:W]
    rays = np.stack([(us - cx) / fx, (vs - cy) / fy, np.ones_like(us, float)], -1) @ R.T
    depth = np.zeros((H, W), np.float32)
    img = np.full((H, W, 3), 80, np.uint8)
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (TABLE_Z - CAM_T[2]) / rays[..., 2]
    table = (rays[..., 2] < 0) & (s > 0) & (s < 2.5)
    depth[table] = s[table]
    img[table] = ORANGE
    px = CAM_T[0] + s * rays[..., 0]
    py = CAM_T[1] + s * rays[..., 1]
    c, sn = math.cos(area["yaw"]), math.sin(area["yaw"])
    lx = c * (px - area["x"]) + sn * (py - area["y"])
    ly = -sn * (px - area["x"]) + c * (py - area["y"])
    a, b, h = area["length"] / 2, area["width"] / 2, area["strip"] / 2
    outer = (np.abs(lx) <= a + h) & (np.abs(ly) <= b + h)
    inner = (np.abs(lx) < a - h) & (np.abs(ly) < b - h)
    tape = table & outer & ~inner
    img[tape] = BLUE
    if note is not None:
        x0, x1, y0, y1 = note
        img[table & (px > x0) & (px < x1) & (py > y0) & (py < y1)] = BLUE
    if line is not None:
        x0, x1, y, width = line
        img[table & (px > x0) & (px < x1) & (np.abs(py - y) < width / 2)] = BLUE
    if person is not None:
        y, x0, x1, z0, z1 = person
        with np.errstate(divide="ignore", invalid="ignore"):
            sp = (y - CAM_T[1]) / rays[..., 1]
        bx, bz = CAM_T[0] + sp * rays[..., 0], CAM_T[2] + sp * rays[..., 2]
        body = (sp > 0) & (bx > x0) & (bx < x1) & (bz > z0) & (bz < z1) & ~(table & (s < sp))
        depth[body] = sp[body]
        img[body] = BLUE
    if occluder is not None:
        cols = (us >= occluder[0]) & (us < occluder[1])
        depth[cols] = 0.3
        img[cols] = (20, 20, 200)
    return img, depth, R, CAM_T.copy()


def locate(**kw):
    img, depth, R, t = render(**kw)
    return T.locate_tape(img, depth, K, K, (R, t), (np.eye(3), np.zeros(3)))


def test_tape_mask_takes_the_tape_but_not_the_table_or_a_red_cup():
    import cv2
    px = np.array([[BLUE, ORANGE, (20, 20, 200), (80, 80, 80)]], np.uint8)
    assert list(P.tape_mask(px)[0] > 0) == [True, False, False, False]
    assert cv2.cvtColor(px[:, :1], cv2.COLOR_BGR2HSV)[0, 0, 0] == pytest.approx(109, abs=3)


def test_finds_the_center_direction_and_size_of_the_taped_area():
    m = locate()
    assert "why" not in m
    assert m["tape"][:2] == pytest.approx([AREA["x"], AREA["y"]], abs=0.01)
    assert m["tape"][2] == pytest.approx(TABLE_Z, abs=0.005)
    assert m["yaw"] == pytest.approx(0.0, abs=math.radians(1.0))
    # the outer edge of the tape: the area plus half a strip on each side
    assert m["length"] == pytest.approx(AREA["length"] + AREA["strip"], abs=0.02)
    assert m["width"] == pytest.approx(AREA["width"] + AREA["strip"], abs=0.02)


@pytest.mark.parametrize("deg", [-14.0, -5.0, 8.0, 20.0])
def test_yaw_is_the_turn_that_squares_the_base_to_the_tape(deg):
    m = locate(area=dict(AREA, yaw=math.radians(deg)))
    assert m["yaw"] == pytest.approx(math.radians(deg), abs=math.radians(1.0))
    assert m["tape"][:2] == pytest.approx([AREA["x"], AREA["y"]], abs=0.01)


def test_rotated_more_than_45_deg_the_other_edge_is_closest_to_the_base_x_axis():
    m = locate(area=dict(AREA, yaw=math.radians(70)))
    assert m["yaw"] == pytest.approx(math.radians(-20), abs=math.radians(1.0))
    assert m["length"] == pytest.approx(AREA["width"] + AREA["strip"], abs=0.02)


def test_works_with_part_of_the_tape_hidden_behind_the_cup():
    img, *_ = render()
    cols = np.where((P.tape_mask(img) > 0).any(axis=0))[0]
    mid = (cols.min() + cols.max()) // 2
    m = locate(occluder=(mid - 40, mid + 40))  # hides the middle of the tape
    assert "why" not in m
    assert m["tape"][:2] == pytest.approx([AREA["x"], AREA["y"]], abs=0.01)
    assert m["yaw"] == pytest.approx(0.0, abs=math.radians(1.0))


def test_follows_the_camera_turned_toward_the_area():
    m = locate(pan=-math.radians(70), area=dict(AREA, x=0.35))
    assert m["tape"][:2] == pytest.approx([0.35, AREA["y"]], abs=0.01)


def test_no_tape_in_view_says_why():
    m = locate(area=dict(AREA, x=5.0))
    assert "tape" not in m and "blue" in m["why"]


def test_fold_direction_and_rectangle_edges():
    assert T.fold_direction(math.pi) == pytest.approx(0.0, abs=1e-9)
    assert T.fold_direction(math.radians(100)) == pytest.approx(math.radians(-80))
    square = [(0, 0), (2, 0), (2, 1), (0, 1)]
    yaw, length, width = T.rectangle_edges(square)
    assert (yaw, length, width) == pytest.approx((0.0, 2.0, 1.0))
    yaw, length, width = T.rectangle_edges(square[1:] + square[:1])
    assert (yaw, length, width) == pytest.approx((0.0, 2.0, 1.0))


def test_blue_clothes_behind_the_table_are_not_the_tape():
    # as on the real robot: a dark blue jacket behind the table outnumbers the tape
    m = locate(person=(-1.5, -0.4, 0.4, 0.75, 1.5))
    assert "why" not in m, m.get("why")
    assert m["tape"][0] == pytest.approx(AREA["x"], abs=0.01)
    assert m["tape"][1] == pytest.approx(AREA["y"], abs=0.01)
    assert m["tape"][2] == pytest.approx(TABLE_Z, abs=0.01)


def test_the_tables_blue_edge_line_is_not_part_of_the_tape():
    # Real robot (stretch-re2-2204): the table's near edge banding passes the tape colour,
    # 1 cm wide and 0.3 m long, 12 cm from the tape at its height. Joined to the tape it
    # made a 0.81 x 0.33 m rectangle that covered a loose cup ("all 1 red cups are inside
    # the tape"). Here the line is 12 cm off the tape's end, at its near side.
    near = AREA["y"] + AREA["width"] / 2 + AREA["strip"] / 2  # the tape's side nearest
    x_end = AREA["x"] - AREA["length"] / 2 - AREA["strip"] / 2
    m = locate(line=(x_end - 0.12 - 0.33, x_end - 0.12, near + 0.03, 0.01))
    assert "why" not in m, m.get("why")
    assert m["length"] == pytest.approx(AREA["length"] + AREA["strip"], abs=0.02)
    assert m["width"] == pytest.approx(AREA["width"] + AREA["strip"], abs=0.02)
    assert m["tape"][:2] == pytest.approx([AREA["x"], AREA["y"]], abs=0.01)


def test_a_small_blue_note_alone_is_not_a_taped_area():
    far = dict(AREA, x=3.0)  # the tape out of view
    m = locate(area=far, note=(-0.05, 0.03, -0.62, -0.54))
    assert "why" in m and "too small" in m["why"]


def test_size_mismatch_accepts_the_whole_tape_in_either_order():
    found = {"length": 0.39, "width": 0.51}
    assert T.size_mismatch(found, 0.50, 0.39, 0.06) is None
    assert T.size_mismatch({"length": 0.53, "width": 0.35}, 0.50, 0.39, 0.06) is None


@pytest.mark.parametrize("length,width,why", [
    (0.26, 0.03, "only part"), (0.49, 0.03, "only part"), (0.69, 0.15, "joined"),
    (0.84, 0.41, "joined"), (0.82, 0.29, "joined")])
def test_size_mismatch_rejects_part_of_the_tape_or_more_than_it(length, width, why):
    # sizes read on the robot (Dec 7) with its 0.50 x 0.39 m tape
    out = T.size_mismatch({"length": length, "width": width}, 0.50, 0.39, 0.06)
    assert out is not None and why in out


def test_size_mismatch_off_when_no_size_is_set():
    assert T.size_mismatch({"length": 0.84, "width": 0.03}, 0.0, 0.0, 0.06) is None


def test_the_rendered_tape_passes_its_own_size_check():
    m = locate()
    size = (AREA["length"] + AREA["strip"], AREA["width"] + AREA["strip"])
    assert T.size_mismatch(m, *size, 0.03) is None
    assert T.size_mismatch(m, 0.80, 0.40, 0.03) is not None


def test_oversize_only_for_a_side_longer_than_the_tape():
    assert T.oversize({"length": 0.74, "width": 0.75}, 0.50, 0.39, 0.06)  # robot, Dec 7
    assert T.oversize({"length": 0.82, "width": 0.29}, 0.50, 0.39, 0.06)
    assert not T.oversize({"length": 0.21, "width": 0.39}, 0.50, 0.39, 0.06)  # part of it
    assert not T.oversize({"length": 0.52, "width": 0.40}, 0.50, 0.39, 0.06)
    assert not T.oversize({"length": 0.9, "width": 0.9}, 0.0, 0.0, 0.06)  # off


def test_find_cup_drops_a_tape_rectangle_bigger_than_the_tape():
    img, depth, R, t = render()
    args = (img, depth, K, K, (R, t), (np.eye(3), np.zeros(3)))
    size = (AREA["length"] + AREA["strip"], AREA["width"] + AREA["strip"], 0.03)
    assert P.tape_rectangle(*args, size=size) is not None
    assert P.tape_rectangle(*args, size=(0.30, 0.20, 0.03)) is None  # it is bigger
    assert P.tape_rectangle(*args, size=(0.80, 0.60, 0.03)) is not None  # part: kept


def robot_frame(name="robot_tape_1m.npz"):
    """A real head-camera frame (stretch-re2-2204, Dec 7; half resolution): the lab's
    tape ~1.1 m ahead and 0.78 m out, the stools, a window and another table behind it,
    and the table's bluish edge next to it."""
    import os

    import cv2
    z = np.load(os.path.join(os.path.dirname(__file__), "data", name))
    img = cv2.imdecode(z["jpg"], cv2.IMREAD_COLOR)
    depth = cv2.imdecode(z["depth_png"], cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000.0
    return (img, depth, z["K_color"].tolist(), z["K_depth"].tolist(),
            (z["R_base"], z["t_base"]), (z["R_cd"], z["t_cd"]))


ROBOT_TAPE = {"hue_min": 98, "hue_max": 115, "sat_min": 40, "val_min": 160}  # robot.yaml


def test_the_real_tape_is_found_whole_from_1_m():
    # Every tape look failed on the robot this way: one strip of the tape, too thin
    m = T.locate_tape(*robot_frame(), step=1, colour=ROBOT_TAPE, size=(0.545, 0.405))
    assert "why" not in m, m.get("why")
    assert m["tape"][:2] == pytest.approx([1.087, -0.775], abs=0.02)
    assert (m["length"], m["width"]) == pytest.approx((0.545, 0.405), abs=0.03)
    assert abs(math.degrees(m["yaw"])) < 1.5
    assert T.size_mismatch(m, 0.545, 0.405, 0.06) is None


def test_the_sim_colours_see_only_a_strip_of_the_real_tape():
    sim = {"hue_min": 95, "hue_max": 130, "sat_min": 120, "val_min": 60}
    m = T.locate_tape(*robot_frame(), step=1, colour=sim)
    assert "tape" not in m and "too small" in m["why"]
