#!/usr/bin/env python3
"""Measure the cup the way find_cup does (same step class, same clock), without moving
anything, and print why each attempt fails. Aim the head first (or run right after a
find_cup run, which leaves it aimed). With the sim up (use_cameras:=true), or on the robot
with the driver and the camera up:
    PYTHONUNBUFFERED=1 python3 sim/check_measure.py --ros-args --params-file <config>

It also prints what find_cup counts as the taped area, the two parts it is made of (the
widest flat blue patch and the rectangle fitted to the tape) and which red cups fall in
each, and saves the color image with them drawn on it, plus the blue and red masks, to
~/stack_cups_logs/check_measure/<time>/ ("all ... red cups are inside the tape").
"""

import os
import time

import cv2
import numpy as np
import rclpy

from stack_cups import perception as P
from stack_cups.cup_finder_controller import BASE_FRAME, FindCup
from stack_cups.robot import CupRobot


def fmt_poly(poly):
    if poly is None:
        return "none"
    p = np.asarray(poly, dtype=float).reshape(-1, 2)
    lo, hi = p.min(axis=0), p.max(axis=0)
    corners = " ".join(f"({x:+.3f},{y:+.3f})" for x, y in p)
    return (f"x {lo[0]:+.3f}..{hi[0]:+.3f}, y {lo[1]:+.3f}..{hi[1]:+.3f} m "
            f"({hi[0] - lo[0]:.2f} x {hi[1] - lo[1]:.2f} m), area "
            f"{cv2.contourArea(p.astype(np.float32)):.3f} m^2; corners {corners}")


def base_to_pixels(xy, z, snap):
    """base_link points (xy at height z) -> color image pixels."""
    (R, t), (R_cd, t_cd) = snap["T_base"], snap["T_cd"]
    pts = np.column_stack([np.asarray(xy, dtype=float).reshape(-1, 2),
                           np.full(len(np.asarray(xy).reshape(-1, 2)), z)])
    in_depth = (pts - np.asarray(t)) @ np.asarray(R)  # inverse of P.to_base
    return P.project(P.to_base(in_depth, R_cd, t_cd), snap["K_color"])


def tape_report(step, out_dir):
    snap, why = step.camera.snapshot(BASE_FRAME)
    if snap is None:
        print("no snapshot:", why, flush=True)
        return
    c = step.cfg
    tape_opts = {"hue_min": c["tape_hue_min"], "hue_max": c["tape_hue_max"],
                 "sat_min": c["tape_sat_min"], "val_min": c["tape_val_min"]}
    red_opts = {"hue_width": c["red_hue_width"], "sat_min": c["red_sat_min"],
                "val_min": c["red_val_min"]}
    args = (snap["depth"], snap["K_depth"], snap["img"], snap["K_color"], snap["T_base"],
            snap["T_cd"])
    patch, height = P.tape_surface(*args, tape_opts)
    rect = P.tape_rectangle(snap["img"], snap["depth"], snap["K_color"], snap["K_depth"],
                            snap["T_base"], snap["T_cd"], tape_opts,
                            (c["tape_length"], c["tape_width"], c["tape_size_tol"]))
    merged = P.merge_areas(patch, rect)
    print(f"tape patch (widest flat blue patch, at z {height}): {fmt_poly(patch)}", flush=True)
    print(f"tape rectangle (fitted to the tape; none if bigger than tape_length x "
          f"tape_width): {fmt_poly(rect)}", flush=True)
    print(f"taped area find_cup uses (hull of both): {fmt_poly(merged)}", flush=True)
    cups, red_mask = P.find_cups(snap["img"], snap["depth"], snap["K_color"], snap["K_depth"],
                                 snap["T_base"], snap["T_cd"], red=red_opts,
                                 min_area=c["red_min_area"],
                                 split={"min_rise": c["split_min_rise"]})
    print(f"{len(cups)} red cups:", flush=True)
    for i, cup in enumerate(cups):
        xy = cup["cup"][:2]
        print(f"  cup {i}: base ({xy[0]:+.3f}, {xy[1]:+.3f}, z {cup['cup'][2]:.3f}), "
              f"in patch {P.in_area(xy, patch)}, in rectangle {P.in_area(xy, rect)}, "
              f"in hull {P.in_area(xy, merged)}", flush=True)

    os.makedirs(out_dir, exist_ok=True)
    img = snap["img"].copy()
    z = height if height is not None else 0.75
    for poly, colour in ((patch, (255, 255, 0)), (rect, (0, 255, 255)), (merged, (255, 0, 255))):
        if poly is not None:
            uv = np.round(base_to_pixels(poly, z, snap)).astype(np.int32)
            cv2.polylines(img, [uv.reshape(-1, 1, 2)], True, colour, 2)
    for i, cup in enumerate(cups):
        u, v = np.round(base_to_pixels(cup["cup"][:2], cup["cup"][2], snap)[0]).astype(int)
        cv2.circle(img, (int(u), int(v)), 8, (0, 255, 0), 2)
        cv2.putText(img, str(i), (int(u) + 10, int(v)), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0, 255, 0), 2)
    cv2.imwrite(os.path.join(out_dir, "color_areas.png"), img)
    cv2.imwrite(os.path.join(out_dir, "blue_mask.png"), P.tape_mask(snap["img"], **tape_opts))
    cv2.imwrite(os.path.join(out_dir, "red_mask.png"), red_mask)
    print(f"saved color_areas.png (cyan: patch, yellow: rectangle, magenta: hull, green: "
          f"cups), blue_mask.png and red_mask.png in {out_dir}", flush=True)


def main():
    robot = CupRobot()
    robot.start("check_measure")
    n = FindCup(robot)
    n.setup()
    try:
        n.wait_for_data()
        print(f"clock: {'sim' if n.get_parameter('use_sim_time').value else 'wall'} time",
              flush=True)
        _, depth = n.camera.latest()
        print("depth frame:", depth[1], flush=True)
        print("TF base<-depth:", n.lookup("base_link", depth[1]), flush=True)
        for i in range(3):
            m = n.measure(full=False)
            print(f"single measure {i + 1}:",
                  None if m is None else (m.get("cup"), m.get("bbox"), m.get("why")), flush=True)
            time.sleep(0.5)
        m = n.measure_fresh()
        print("measure_fresh:", None if m is None else (m["cup"], m["spread"]),
              "| misses:", n.camera.last_miss, flush=True)
        out_dir = os.path.expanduser(
            os.path.join("~/stack_cups_logs/check_measure", time.strftime("%Y%m%d-%H%M%S")))
        tape_report(n, out_dir)
    finally:
        robot.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
