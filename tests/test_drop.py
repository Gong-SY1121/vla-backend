"""test_drop.py —— 搬运途中「方块从夹爪滑落」监测的纯逻辑单测（不需要 MuJoCo）。

覆盖：
  1. _cube_drop_check：方块被稳稳夹在捏合点正下方（dz≈GRASP_DZ、dxy≈0）-> 不报；
     方块滑落到桌面（dz 拉大）-> 报掉落；被甩到旁边（dxy 拉大）-> 报掉落；
     找不到 cube_<颜色> body -> 不报（兼容 mock / 旧场景）
  2. run_loop 里：在「抬起 / 平移搬运 / 下降放置」任一帧检测到方块掉到桌上，打印一次
     [掉落] 行（带阶段名、方块高度、垂直/水平差、指尖开口），同一任务里不重复刷屏；
     正常夹着走完全程不打印 [掉落]；松爪之后「把手抬开」不再监测（否则会误报）。

运行：python tests/test_drop.py
"""
import contextlib
import io
import os
import sys
import types

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "sim"))
sys.path.insert(0, os.path.join(ROOT, "tests"))

# ---- mock mujoco / egl_patch / look ----
_mj = types.ModuleType("mujoco")
for _n in ("MjModel", "MjData", "mj_kinematics", "mj_comPos", "mj_jac",
           "mj_step", "mj_forward", "mjv_initGeom"):
    setattr(_mj, _n, lambda *a, **k: None)
sys.modules.setdefault("mujoco", _mj)
sys.modules.setdefault("egl_patch", types.ModuleType("egl_patch"))

_look = types.ModuleType("look")
_look.CUBE_HALF = 0.022
_look.LOOK_POSE = np.zeros(7)
for _n in ("plane_grid", "shoot", "detect", "detect_verbose", "zones_from_model"):
    setattr(_look, _n, lambda *a, **k: {} if _n != "zones_from_model" else {})
sys.modules["look"] = _look

import pick_live as P  # noqa: E402


# ---------- 1. _cube_drop_check ----------
class _BodyId:
    def __init__(self, i):
        self.id = i


class _Model:
    ids = {"hand": 0, "cube_yellow": 1}

    def body(self, name):
        if name not in self.ids:
            raise KeyError(name)
        return _BodyId(self.ids[name])


class _Data:
    def __init__(self):
        self.xpos = np.zeros((2, 3))


def test_cube_drop_check_cases():
    model, data = _Model(), _Data()
    pinch_p = np.array([0.27, 0.0, 0.222])
    # 正常夹着：方块中心在捏合点下方 GRASP_DZ
    data.xpos[1] = pinch_p - [0, 0, P.GRASP_DZ]
    dropped, cz, dz, dxy = P._cube_drop_check(model, data, "yellow", pinch_p)
    assert not dropped and abs(dz - P.GRASP_DZ) < 1e-9 and dxy < 1e-9
    # 滑落到桌面：方块 z=0.022，捏合点 z=0.222 -> 垂直差 0.2m
    data.xpos[1] = [0.27, 0.0, 0.022]
    dropped, cz, dz, dxy = P._cube_drop_check(model, data, "yellow", pinch_p)
    assert dropped and abs(cz - 0.022) < 1e-9 and dz > 0.15
    # 掉在桌上但捏合点也很低（下降放置末端，捏合点 0.0245）：不算掉落
    dropped, _, _, _ = P._cube_drop_check(model, data, "yellow",
                                          np.array([0.27, 0.0, 0.0245]))
    assert not dropped
    # 水平被甩开 6cm：算脱手
    data.xpos[1] = pinch_p + [0.06, 0.0, -P.GRASP_DZ]
    dropped, cz, dz, dxy = P._cube_drop_check(model, data, "yellow", pinch_p)
    assert dropped and abs(dxy - 0.06) < 1e-9 and abs(dz - P.GRASP_DZ) < 1e-9
    # 模型里没有这个 cube body：不报（mock / 旧场景兼容）
    dropped, cz, dz, dxy = P._cube_drop_check(model, data, "red", pinch_p)
    assert not dropped


# ---------- 2. run_loop 集成 ----------
class _Opt:
    timestep = 0.002


class _LoopBody:
    def __init__(self, i):
        self.id = i


class _LoopModel:
    opt = _Opt()
    nv = 9
    _ids = {"hand": 0, "cube_yellow": 1, "cube_green": 2}

    def body(self, name):
        return _LoopBody(self._ids.get(name, 0))


class _LoopData:
    def __init__(self):
        self.qpos = np.zeros(9)
        self.ctrl = np.zeros(9)
        self.ctrl[7] = 255.0
        self.time = 0.0
        self.xmat = np.eye(3).reshape(1, 9)
        self.xpos = np.zeros((3, 3))
        self.qpos[7] = 0.04


class _FakeViewer:
    def __init__(self, max_frames):
        self.frames = 0
        self.max_frames = max_frames
        self.closed = False

    def is_running(self):
        return not self.closed

    def sync(self):
        self.frames += 1
        if self.frames >= self.max_frames:
            self.closed = True

    def set_texts(self, *a, **k):
        pass


def _run_with_cube_fall(fall_delay_frames=None, max_frames=160):
    """跑一段 [伸向 yellow -> 抬起 -> 平移搬运 -> 下降放置 -> 松爪 -> 把手抬开 -> 结束]；
    fall_delay_frames 给定时，第 N 帧起把 yellow 方块放到桌面上（模拟滑落）。"""
    model, data = _LoopModel(), _LoopData()
    viewer = _FakeViewer(max_frames=max_frames)
    mj = sys.modules["mujoco"]
    PINCH = np.array([0.30, 0.0, 0.22])

    orig = (mj.mj_step, P.time.sleep, P.pinch, P.plan_joint_move, P._joint_path_min_z,
            P.solve_ik, P.PHASES, P.RETRY_TO, P.STATUS_FILE)
    frames = [0]

    def fake_step(m, d):
        d.time += _Opt.timestep
        frames[0] += 1
        if fall_delay_frames is not None and frames[0] >= fall_delay_frames:
            d.xpos[1] = [0.30, 0.0, 0.022]       # 掉回桌面
        else:
            d.xpos[1] = PINCH - [0.0, 0.0, P.GRASP_DZ]

    try:
        mj.mj_step = fake_step
        P.time.sleep = lambda s: None
        P.pinch = lambda m, d: PINCH.copy()
        P.plan_joint_move = lambda *a, **k: np.zeros(7)
        P._joint_path_min_z = lambda *a, **k: 0.2
        P.solve_ik = lambda *a, **k: np.zeros(7)
        P.PHASES = [
            ("准备", 0.05, "hold", None),
            ("伸向 yellow 上方（高空转向）", 0.10, "jmove", (PINCH.copy(), P.R_DES)),
            ("抬起", 0.30, "move", (PINCH.copy(), P.R_DES)),
            ("平移搬运", 0.30, "jmove", (PINCH.copy(), P.R_DES)),
            ("下降放置", 0.30, "move", (PINCH.copy(), P.R_DES)),
            ("松爪", 0.20, "grip", 255.0),
            ("等方块站稳", 0.10, "hold", None),
            ("把手抬开", 0.20, "move", (PINCH.copy(), P.R_DES)),
            ("结束", 99999.0, "hold", None),
        ]
        P.RETRY_TO = {}
        P.STATUS_FILE = ""
        os.environ.pop("SIM_WATCH", None)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            P.run_loop(model, data, viewer, stop_at_end=False)
        return buf.getvalue()
    finally:
        (mj.mj_step, P.time.sleep, P.pinch, P.plan_joint_move, P._joint_path_min_z,
         P.solve_ik, P.PHASES, P.RETRY_TO, P.STATUS_FILE) = orig


def test_run_loop_reports_drop_once_in_lift():
    # 前 25 帧（准备 25 帧不到 -> 伸向 yellow 段）之后方块还在；约第 40 帧进入「抬起」时掉落
    out = _run_with_cube_fall(fall_delay_frames=40)
    lines = [ln for ln in out.splitlines() if "[掉落]" in ln]
    assert len(lines) == 1, out
    ln = lines[0]
    assert "yellow" in ln and ("抬起" in ln or "平移搬运" in ln), ln
    assert "z=0.022" in ln and "指尖开口" in ln
    # 正常夹着不误报
    out2 = _run_with_cube_fall(fall_delay_frames=None)
    assert "[掉落]" not in out2, out2


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print("共 %d 个用例全部通过" % len(tests))
