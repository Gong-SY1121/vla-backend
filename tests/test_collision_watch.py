"""tests/test_collision_watch.py —— 擦碰监测逻辑的纯 numpy 单测（不需要 MuJoCo）

覆盖：
  - 非目标方块被推动（单帧位移 > 阈值）→ 报告 push
  - 当前目标方块移动 → 豁免（正常抓取/搬运）
  - 非目标方块与夹爪/手指/手臂 geom 接触 → 报告 contact
  - 当前目标方块与夹爪接触 → 豁免
  - 阶段名里不带颜色时沿用上一个目标色
运行：
    python tests/test_collision_watch.py
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIM = os.path.join(ROOT, "sim")
if SIM not in sys.path:
    sys.path.insert(0, SIM)

from collision_watch import CollisionWatch   # noqa: E402


class _FakeModel:
    def __init__(self, names, body_of_geom):
        self.nbody = len(names)
        self._names = names
        self.ngeom = len(body_of_geom)
        self.geom_bodyid = np.array(body_of_geom, dtype=int)


class _FakeContact:
    def __init__(self, geom1, geom2):
        self.geom1 = geom1
        self.geom2 = geom2


class _FakeData:
    def __init__(self, cube_pos, contact_pairs=None):
        # body: 0=world, 1=red, 2=blue, 3=green, 4=hand, 5=left_finger, 6=link7
        self.xpos = np.zeros((7, 3), dtype=float)
        self.xpos[1] = cube_pos.get("red", [0.40, 0.00, 0.022])
        self.xpos[2] = cube_pos.get("blue", [0.37, 0.18, 0.022])
        self.xpos[3] = cube_pos.get("green", [0.37, -0.18, 0.022])
        self.contact = [_FakeContact(*p) for p in (contact_pairs or [])]
        self.ncon = len(self.contact)


def _make_watch(data, push_mm=3.0):
    names = ["world", "cube_red", "cube_blue", "cube_green", "hand", "left_finger", "link7"]
    # geom: 0..2 = 三个方块（对应 body 1/2/3）；3 = hand；4 = finger；5 = link7；6 = 世界
    geom_body = [1, 2, 3, 4, 5, 6, 0]
    model = _FakeModel(names, geom_body)
    return CollisionWatch(model, data, name_of=lambda i: names[i], push_mm=push_mm)


def test_static_no_events():
    data = _FakeData({})
    w = _make_watch(data)
    w.observe("准备", 0, data)
    w.observe("结束（拖动鼠标看看）", 99, data)
    assert w.report() is True
    assert w.events == []


def test_push_non_target_detected():
    data = _FakeData({})
    w = _make_watch(data)
    w.observe("伸向 red 上方（高空转向）", 1, data)   # 当前目标 = red
    data.xpos[3] = [0.37, -0.18 + 0.010, 0.022]      # green 被推动 10mm
    w.observe("伸向 red 上方（高空转向）", 1, data)
    assert len(w.events) == 1
    e = w.events[0]
    assert e["kind"] == "push" and e["color"] == "green"
    assert abs(e["value_mm"] - 10.0) < 1e-6
    assert w.report() is False


def test_target_move_exempt():
    data = _FakeData({})
    w = _make_watch(data)
    w.observe("垂直下降", 2, data)                   # 还没进任务：current_color=None
    w.observe("伸向 red 上方（高空转向）", 1, data)   # 目标 = red
    for i in range(5):
        data.xpos[1] = [0.40, 0.00, 0.022 + 0.01 * (i + 1)]
        w.observe("抬起", 6, data)
    assert w.events == []


def test_contact_non_target_detected():
    data = _FakeData({})                             # 开始没有接触
    w = _make_watch(data)
    w.observe("伸向 red 上方（高空转向）", 1, data)   # 目标 = red
    data.contact = [_FakeContact(3, 2)]              # hand geom(3) 接触 green 方块 geom(2)
    data.ncon = 1
    w.observe("抬起", 6, data)
    assert len(w.events) == 1
    assert w.events[0]["kind"] == "contact" and w.events[0]["color"] == "green"


def test_contact_target_exempt():
    data = _FakeData({})
    w = _make_watch(data)
    w.observe("伸向 red 上方（高空转向）", 1, data)   # 目标 = red
    data.contact = [_FakeContact(4, 0)]              # finger geom(4) 接触 red 方块 geom(0)
    data.ncon = 1
    w.observe("夹稳", 4, data)
    assert w.events == []


def test_phase_color_carries_over():
    data = _FakeData({})
    w = _make_watch(data)
    w.observe("伸向 blue 上方（高空转向）", 12, data)
    assert w.current_color == "blue"
    w.observe("垂直下降", 13, data)                  # 名字里没颜色 → 沿用 blue
    data.xpos[1] = [0.40 + 0.008, 0.0, 0.022]        # red 被碰走 8mm（此时目标是 blue）
    w.observe("垂直下降", 13, data)
    assert len(w.events) == 1 and w.events[0]["color"] == "red"


def test_small_jitter_ignored():
    data = _FakeData({})
    w = _make_watch(data)
    w.observe("伸向 red 上方（高空转向）", 1, data)
    data.xpos[3] = [0.37, -0.18 + 0.001, 0.022]      # 只动了 1mm，低于 3mm 阈值
    w.observe("伸向 red 上方（高空转向）", 1, data)
    assert w.events == []


def _main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in tests:
        fn()
        print("PASS", fn.__name__)
    print("全部 %d 个用例通过" % len(tests))


if __name__ == "__main__":
    _main()
