"""test_stack.py —— 叠放（把一块放到另一块正上方）的纯逻辑测试，不需要 MuJoCo。

用 mock 顶替 mujoco / look，只测 brain.task 换算与 pick_live 阶段高度：
  1. 云端 plan {"pick":"red","on":"blue"} → 落点 x/y = 蓝色中心，z = 蓝块中心 + 方块高 + 余量（被搬方块中心）
  2. 规则版 "把红色方块放到蓝色方块上面" 得到同样的落点
  3. 方位词指令（左边/右边）和普通指令不受影响
  4. 各种非法/不可行叠放被跳过（叠自己、底座被搬走、底座不存在、同底座叠两块）
  5. pick_live.make_phases：搬运/放置/抬开高度正确，松爪时方块底部略高于蓝块顶面

运行：python tests/test_stack.py
"""
import os
import sys
import math
import types

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "sim"))
sys.path.insert(0, os.path.join(ROOT, "tests"))

# ---- mock mujoco / egl_patch / look（brain 顶层 import look，look 顶层 import mujoco）----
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
CUBE_H = 2 * 0.022
# stack_drop 返回的是「被搬方块中心」应到的位置（桌面块顶面 0.044 + 余量 0.004 + 半高 0.022）
EXPECT_Z = FOUND["blue"][2] + CUBE_H + brain.STACK_CLEAR   # 0.070


def test_to_tasks_stack_geometry():
    tasks = brain.to_tasks([{"pick": "red", "on": "blue"}], FOUND,
                           np.zeros((480, 640)), np.zeros((480, 640)))
    assert len(tasks) == 1
    color, drop = tasks[0]
    assert color == "red"
    assert np.allclose(drop[:2], FOUND["blue"][:2], atol=1e-6)
    assert abs(drop[2] - EXPECT_Z) < 1e-6, drop
    # 落点 drop 是被搬方块中心：它底面（drop.z - 半高）应略高于蓝块顶面
    bottom = drop[2] - 0.022
    assert bottom > FOUND["blue"][2] + 0.022, (bottom, FOUND["blue"][2] + 0.022)
    assert abs(bottom - (FOUND["blue"][2] + 0.022) - brain.STACK_CLEAR) < 1e-9


def test_rule_plan_stack():
    tasks = brain.rule_plan(FOUND, "把红色方块放到蓝色方块上面")
    assert len(tasks) == 1, tasks
    color, drop = tasks[0]
    assert color == "red"
    assert np.allclose(drop[:2], FOUND["blue"][:2], atol=1e-6)
    assert abs(drop[2] - EXPECT_Z) < 1e-6


def test_rule_plan_stack_english():
    tasks = brain.rule_plan(FOUND, "put red on top of blue")
    assert len(tasks) == 1
    c, d = tasks[0]
    assert c == "red"
    assert np.allclose(d[:2], FOUND["blue"][:2], atol=1e-6)


def test_rule_plan_does_not_move_base():
    # 规则版不能再把蓝色当成要搬的方块（原来会搬红+蓝两块）
    tasks = brain.rule_plan(FOUND, "把红色方块放到蓝色方块上面")
    assert [c for c, _ in tasks] == ["red"]


def test_rule_plan_side_unaffected():
    # 用不贴桌面边界的一对（青色在 y=0.34，左边 x=0.27 在允许范围内）
    tasks = brain.rule_plan(FOUND, "把紫色方块放到青色方块左边")
    assert len(tasks) == 1, tasks
    c, d = tasks[0]
    assert c == "purple"
    assert abs(d[2] - 0.022) < 1e-9
    assert abs(d[0] - (FOUND["cyan"][0] - 0.10)) < 1e-6, d
    assert abs(d[1] - FOUND["cyan"][1]) < 1e-6, d


def test_rule_plan_free_spot_unaffected():
    tasks = brain.rule_plan(FOUND, "把红色方块搬到空的地方")
    assert len(tasks) == 1
    c, d = tasks[0]
    assert c == "red" and abs(d[2] - 0.022) < 1e-9


def test_to_tasks_skips_when_base_missing():
    tasks = brain.to_tasks([{"pick": "red", "on": "pink"}], FOUND,
                           np.zeros((480, 640)), np.zeros((480, 640)))
    assert tasks == []


def test_to_tasks_skips_base_also_picked():
    # 计划里既搬蓝又叠红到蓝上：蓝色是底座 → 被跳过不搬
    tasks = brain.to_tasks([{"pick": "blue", "side": "right", "ref": "red"},
                            {"pick": "red", "on": "blue"}], FOUND,
                           np.zeros((480, 640)), np.zeros((480, 640)))
    assert [c for c, _ in tasks] == ["red"], tasks
    c, d = tasks[0]
    assert np.allclose(d[:2], FOUND["blue"][:2], atol=1e-6)


def test_to_tasks_only_single_layer():
    # 同一底座不能叠两块
    tasks = brain.to_tasks([{"pick": "red", "on": "blue"},
                            {"pick": "green", "on": "blue"}], FOUND,
                           np.zeros((480, 640)), np.zeros((480, 640)))
    assert [c for c, _ in tasks] == ["red"], tasks


def test_to_tasks_stack_on_self_rejected():
    tasks = brain.to_tasks([{"pick": "red", "on": "red"}], FOUND,
                           np.zeros((480, 640)), np.zeros((480, 640)))
    assert tasks == []


def test_make_phases_stack_heights():
    pos, R = grasp_pose.grasp_pose(FOUND["red"], 0.0)
    drop = brain.stack_drop(FOUND["blue"])
    phases, _ = P.make_phases([("red", drop)], {"red": (pos, R)})
    by_name = {n: (k, a) for n, _, k, a in phases}
    pre_pos, pre_R = P._split_move_arg(by_name["伸向 red 上方（高空转向）"][1])
    carry_pos, _ = P._split_move_arg(by_name["平移搬运"][1])
    put_pos, _ = P._split_move_arg(by_name["下降放置"][1])
    up_pos, _ = P._split_move_arg(by_name["把手抬开"][1])
    assert np.allclose(pre_pos, FOUND["red"] + [0, 0, P.SAFE_H])
    assert np.allclose(carry_pos, drop + [0, 0, P.SAFE_H])
    # 下降放置把捏合中心放到 drop + GRASP_DZ：方块中心正好落在 drop
    assert np.allclose(put_pos, drop + [0, 0, P.GRASP_DZ])
    assert np.allclose(up_pos, drop + [0, 0, P.SAFE_H])
    # 松爪瞬间被夹方块底部（中心 = 捏合点 - GRASP_DZ，半高 0.022）应高于蓝块顶面（0.044）
    release_bottom = put_pos[2] - P.GRASP_DZ - 0.022
    assert release_bottom > FOUND["blue"][2] + 0.022
    assert abs(release_bottom - (FOUND["blue"][2] + 0.022) - brain.STACK_CLEAR) < 1e-9
    print("  松爪时被夹方块底面 z=%.3f，蓝块顶面 z=%.3f，余量 %.1f mm"
          % (release_bottom, FOUND["blue"][2] + 0.022,
             (release_bottom - (FOUND["blue"][2] + 0.022)) * 1000))


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print("共 %d 个用例全部通过" % len(tests))
