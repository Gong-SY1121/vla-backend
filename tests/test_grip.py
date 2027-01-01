"""test_grip.py —— 抓取力度 / 防滑 / 放置高度的纯逻辑测试（不需要 MuJoCo）。

检查：
  1. 夹爪夹持力：K_GRIP 默认 20，44mm 方块单指法向力与重量/摩擦余量足够
  2. 两个场景文件里 6 块方块都带高摩擦 + condim=4（扭转摩擦）
  3. 抓取高度 GRASP_DZ 让指尖垫整个落在方块侧面内（夹在正中）
  4. 桌面放置：捏合中心 = 落点(方块中心) + GRASP_DZ，方块底面正好落在 z=0，不再压进桌面 8mm
  5. 叠放放置：松爪时被搬方块底面仍比下方方块顶面高 STACK_CLEAR

运行：python tests/test_grip.py
"""
import os
import sys
import types
import xml.etree.ElementTree as ET

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "sim"))
sys.path.insert(0, os.path.join(ROOT, "tests"))

# ---- mock mujoco / egl_patch / look（同 test_stack）----
_mj = types.ModuleType("mujoco")
for _n in ("MjModel", "MjData", "mj_kinematics", "mj_comPos", "mj_jac",
           "mj_step", "mj_forward", "mjv_initGeom"):
    setattr(_mj, _n, lambda *a, **k: None)
sys.modules.setdefault("mujoco", _mj)
sys.modules.setdefault("egl_patch", types.ModuleType("egl_patch"))

_look = types.ModuleType("look")
_look.CUBE_HALF = 0.022
_look.LOOK_POSE = np.zeros(7)
_look.plane_grid = lambda *a, **k: None
_look.shoot = lambda *a, **k: None
_look.detect = lambda *a, **k: {}
_look.detect_verbose = lambda *a, **k: {}
sys.modules["look"] = _look

import brain          # noqa: E402
import grasp_pose     # noqa: E402
import pick_live as P  # noqa: E402

FOUND = {
    "red":    np.array([0.40,  0.00, 0.022]),
    "blue":   np.array([0.37,  0.18, 0.022]),
    "green":  np.array([0.37, -0.18, 0.022]),
    "cyan":   np.array([0.37,  0.34, 0.022]),
    "purple": np.array([0.37, -0.34, 0.022]),
    "yellow": np.array([0.29,  0.00, 0.022]),
}


def test_grip_force_margin():
    # 方块 44mm 宽、指尖垫内侧面在 finger 局部 y=1.5mm：两指各张开 q=22-1.5=20.5mm 时贴住方块
    q = 0.022 - 0.0015
    tendon = q                       # split 腱长 = 0.5*q1 + 0.5*q2 = q
    per_finger = 0.5 * 100.0 * P.K_GRIP * tendon   # 单指法向力
    weight = 0.044 ** 3 * 1000.0 * 9.81            # 方块重（密度默认 1000，边长 44mm）
    assert P.K_GRIP >= 20.0, P.K_GRIP
    assert per_finger >= 15.0, per_finger          # 默认应达到 ~20N/指
    mu = 2.0                                       # 场景里方块的滑动摩擦系数
    assert 2 * mu * per_finger >= 50 * weight, (per_finger, weight)


def test_scene_cubes_friction_condim():
    for name in ("my_scene.xml", "my_scene_yaw.xml"):
        path = os.path.join(ROOT, "sim", "assets", "franka_emika_panda", name)
        root = ET.parse(path).getroot()
        cubes = [g for b in root.iter("body") if b.get("name", "").startswith("cube_")
                 for g in b.findall("geom")]
        assert len(cubes) == 6, (name, len(cubes))
        for g in cubes:
            assert g.get("condim") == "4", (name, g.get("name"), g.get("condim"))
            fr = [float(v) for v in g.get("friction", "").split()]
            assert len(fr) == 3, (name, fr)
            assert fr[0] >= 1.8 and fr[1] >= 0.015, (name, fr)


def test_grasp_height_centered():
    pad_half = 0.0085              # fingertip_pad_collision_1 的半高（见 panda.xml）
    cube_half = 0.022
    assert 0.0 < P.GRASP_DZ <= 0.004, P.GRASP_DZ
    # 指尖垫上下边都落在方块侧面范围内（夹在方块高度正中，不是只夹上半边）
    assert P.GRASP_DZ + pad_half <= cube_half, (P.GRASP_DZ, pad_half)
    assert P.GRASP_DZ - pad_half >= -cube_half


def test_table_place_no_penetration():
    drop = np.array([0.30, 0.12, 0.022])          # 桌面落点：方块中心 z=0.022
    phases, _ = P.make_phases([("red", drop)],
                              {"red": grasp_pose.grasp_pose(FOUND["red"], 0.0)})
    by_name = {n: a for n, _, _, a in phases}
    pick_pt, _ = P._split_move_arg(by_name["垂直下降"])
    assert abs(pick_pt[2] - (FOUND["red"][2] + P.GRASP_DZ)) < 1e-9
    put_pos, _ = P._split_move_arg(by_name["下降放置"])
    assert np.allclose(put_pos[:2], drop[:2])
    assert abs(put_pos[2] - (drop[2] + P.GRASP_DZ)) < 1e-9
    # 松爪时被夹方块中心 = 捏合中心 - GRASP_DZ = 0.022，底面正好 z=0（旧版会低 8mm 压进桌面）
    cube_center = put_pos[2] - P.GRASP_DZ
    assert abs(cube_center - 0.022) < 1e-9, cube_center
    assert abs((cube_center - 0.022) - 0.0) < 1e-9


def test_stack_place_clearance():
    drop = brain.stack_drop(FOUND["blue"])
    phases, _ = P.make_phases([("red", drop)],
                              {"red": grasp_pose.grasp_pose(FOUND["red"], 0.0)})
    by_name = {n: a for n, _, _, a in phases}
    put_pos, _ = P._split_move_arg(by_name["下降放置"])
    held_bottom = (put_pos[2] - P.GRASP_DZ) - 0.022
    blue_top = FOUND["blue"][2] + 0.022
    assert abs(held_bottom - blue_top - brain.STACK_CLEAR) < 1e-9, \
        (held_bottom, blue_top, brain.STACK_CLEAR)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print("共 %d 个用例全部通过" % len(tests))
