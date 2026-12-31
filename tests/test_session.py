"""test_session.py —— 会话记忆 + 连续指令的纯逻辑测试（不需要 MuJoCo / WSL）。

覆盖：
  1. split_instructions：多参数 / ；;/换行 拆分 / 空白清理
  2. SessionMemory：保存加载往返、位置更新、历史记录、损坏文件兜底
  3. resolve：把「它/刚才那块」换成上一句搬过的颜色；已明确写颜色时不动
  4. memory.context()：给云端模型的上下文摘要
  5. run_loop(stop_at_end=True)：做完最后阶段就返回且不关窗口（连续多句不卡死）

运行：python tests/test_session.py
"""
import os
import sys
import json
import tempfile
import types

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "sim"))
sys.path.insert(0, os.path.join(ROOT, "tests"))

import sim_memory  # noqa: E402


# ---------- 1. 指令拆分 ----------
def test_split_instructions():
    sp = sim_memory.split_instructions
    assert sp([]) == []
    assert sp(["把红色放到蓝色旁边"]) == ["把红色放到蓝色旁边"]
    # 多个参数各算一句
    assert sp(["把红色放到蓝色旁边", "把黄色放到红色左边"]) == \
        ["把红色放到蓝色旁边", "把黄色放到红色左边"]
    # 单参数按 ；; 换行 拆
    assert sp(["把红色放到蓝色旁边；把黄色放到红色左边"]) == \
        ["把红色放到蓝色旁边", "把黄色放到红色左边"]
    assert sp(["a; b\nc"]) == ["a", "b", "c"]
    # 空片段、空白丢弃
    assert sp(["；;  \n"]) == []
    # 英文逗号不拆（指令里本来可能有逗号）
    assert sp(["把红色、蓝色放到左边,一个左一个右"]) == ["把红色、蓝色放到左边,一个左一个右"]


# ---------- 2. 记忆持久化 ----------
def test_memory_roundtrip_and_record():
    d = tempfile.mkdtemp()
    path = os.path.join(d, "sim_memory.json")
    m = sim_memory.SessionMemory(path)
    assert m.history == [] and m.positions == {} and m.last_moved == ""
    m.update_positions({"red": np.array([0.4, 0.0, 0.022]),
                        "blue": [0.37, 0.18, 0.022]})
    assert m.positions["red"] == [0.4, 0.0, 0.022]
    m.record("把红色放到蓝色旁边", "规则版", [("red", np.array([0.25, 0.14, 0.022]))])
    assert m.last_moved == "red"
    assert m.last_instruction == "把红色放到蓝色旁边"
    assert m.history[-1]["moved"] == ["red"]
    assert m.history[-1]["ok"] is True
    # 落点也写进位置记忆
    assert m.positions["red"] == [0.25, 0.14, 0.022]

    # 重新加载：历史、位置、last_moved 都在
    m2 = sim_memory.SessionMemory(path)
    assert m2.last_moved == "red"
    assert m2.last_instruction == "把红色放到蓝色旁边"
    assert m2.positions["blue"] == [0.37, 0.18, 0.022]
    assert len(m2.history) == 1
    assert m2.history[0]["tasks"] == [["red", 0.25, 0.14, 0.022]]


def test_memory_trim_history():
    m = sim_memory.SessionMemory(None)
    for i in range(sim_memory.MAX_HISTORY + 5):
        m.record("指令%d" % i, "测试", [("red", np.array([0.3, 0.0, 0.022]))])
    assert len(m.history) == sim_memory.MAX_HISTORY
    assert m.history[-1]["instruction"] == "指令%d" % (sim_memory.MAX_HISTORY + 4)


def test_memory_corrupt_file_tolerated():
    d = tempfile.mkdtemp()
    path = os.path.join(d, "sim_memory.json")
    with open(path, "w", encoding="utf-8") as f:
        f.write("{坏掉的 json")
    m = sim_memory.SessionMemory(path)
    assert m.history == [] and m.last_moved == ""


def test_record_aborted_and_skipped():
    m = sim_memory.SessionMemory(None)
    m.record("把红色放到蓝色上面", "云端", [("red", np.array([0.37, 0.18, 0.078]))],
             aborted=True, note="连续抓空，提前中止")
    h = m.history[-1]
    assert h["ok"] is False and "连续抓空" in h["note"]
    m.record("把绿色挪走", "云端", [], note="没有可执行任务，已跳过")
    assert m.history[-1]["moved"] == []
    # 没搬动方块时 last_moved 保留上一次的值，供下一句「它」指代
    assert m.last_moved == "red"


# ---------- 3. 代词解析 ----------
def test_resolve_pronoun():
    m = sim_memory.SessionMemory(None)
    assert m.resolve("把它移到黄色方块左边") == "把它移到黄色方块左边"   # 没记忆不动
    m.record("把红色放到蓝色旁边", "规则版", [("red", np.array([0.25, 0.14, 0.022]))])
    assert m.resolve("把它放到绿色方块旁边") == "把红色放到绿色方块旁边"
    assert m.resolve("把它和黄色都搬走") == "把红色和黄色都搬走"
    # 已明确写颜色时原样返回
    assert m.resolve("把蓝色放到绿色旁边") == "把蓝色放到绿色旁边"
    # 没有代词时原样返回
    assert m.resolve("搬走蓝色方块") == "搬走蓝色方块"
    # 英文 it
    assert m.resolve("put it next to blue") == "put red next to blue"


# ---------- 4. 给模型的上下文 ----------
def test_context_text():
    m = sim_memory.SessionMemory(None)
    assert m.context() == ""
    m.record("把红色放到蓝色旁边", "规则版", [("red", np.array([0.25, 0.14, 0.022]))])
    m.record("把黄色放到红色左边", "云 端", [("yellow", np.array([0.15, 0.14, 0.022]))],
             aborted=True)
    ctx = m.context()
    assert "把红色放到蓝色旁边" in ctx
    assert "把黄色放到红色左边" in ctx
    assert "yellow" in ctx and "未成功" in ctx
    assert "上一句搬过的方块：yellow" in ctx
    # max_turns=1 只看最近一条
    ctx1 = m.context(max_turns=1)
    assert "把红色放到蓝色旁边" not in ctx1 and "把黄色放到红色左边" in ctx1


# ---------- 5. run_loop(stop_at_end) 逻辑（mock mujoco/look） ----------
def _import_pick_live_mocked():
    mj = types.ModuleType("mujoco")
    for n in ("MjModel", "MjData", "mj_kinematics", "mj_comPos", "mj_jac",
              "mj_step", "mj_forward", "mjv_initGeom"):
        setattr(mj, n, lambda *a, **k: None)
    sys.modules.setdefault("mujoco", mj)
    sys.modules.setdefault("egl_patch", types.ModuleType("egl_patch"))
    look = sys.modules.get("look")
    if look is None:
        look = types.ModuleType("look")
        look.CUBE_HALF = 0.022
        look.LOOK_POSE = np.zeros(7)
        sys.modules["look"] = look
    import pick_live
    return pick_live


def test_run_loop_stop_at_end_returns_without_closing():
    P = _import_pick_live_mocked()
    sys.path.insert(0, os.path.join(ROOT, "sim"))
    import sim_memory  # noqa (already)

    class Opt:
        timestep = 0.002

    class Model:
        opt = Opt()
        nv = 9

        class body:  # noqa
            pass

        def __init__(self):
            self.body_obj = types.SimpleNamespace(id=0)

        def body(self, name):  # noqa
            return self.body_obj

    class Data:
        def __init__(self):
            self.qpos = np.zeros(9)
            self.ctrl = np.zeros(9)
            self.ctrl[7] = 255.0
            self.time = 0.0
            self.xmat = np.tile(np.eye(3).ravel(), (1, 1))
            self.xpos = np.zeros((1, 3))

    class FakeViewer:
        def __init__(self):
            self.closed = False
            self.synced = 0

        def is_running(self):
            return not self.closed

        def sync(self):
            self.synced += 1

        def set_texts(self, *a, **k):
            pass

    model, data = Model(), Data()

    def _step(model, data_unused=None):
        model_opt = model.opt.timestep
        data.time += model_opt

    mj = sys.modules["mujoco"]
    mj.mj_step = lambda model, data: setattr(data, "time", data.time + model.opt.timestep)
    P.pinch = lambda model, data: np.zeros(3)
    _orig_sleep = P.time.sleep
    P.time.sleep = lambda s: None
    os.environ.pop("SIM_WATCH", None)
    os.environ.pop("SIM_STATUS_FILE", None)

    P.PHASES = [("准备", 0.02, "hold", None), ("结束", 99999.0, "hold", None)]
    P.RETRY_TO = {}
    viewer = FakeViewer()
    try:
        aborted = P.run_loop(model, data, viewer, stop_at_end=True)
        assert aborted is False
        assert viewer.is_running()          # 窗口没被关掉，可以接着做下一句
        assert data.time >= 0.6
        # 跑第二句：重新生成剧本后还能继续跑
        data.time = 0.0
        aborted2 = P.run_loop(model, data, viewer, stop_at_end=True)
        assert aborted2 is False and viewer.is_running() and data.time >= 0.6
    finally:
        P.time.sleep = _orig_sleep




# ---------- 6. main 的多句循环 / 记忆落盘 / 收件箱 ----------
def test_main_runs_queue_and_uses_memory():
    import types as _types
    P = _import_pick_live_mocked()
    mj = sys.modules["mujoco"]

    class FakeModel:
        def __init__(self):
            self.actuator_gainprm = np.zeros((8, 3))
            self.actuator_biasprm = np.zeros((8, 3))
            self.opt = _types.SimpleNamespace(timestep=0.002)
            self.nv = 9
            self._body = _types.SimpleNamespace(id=0)

        @staticmethod
        def from_xml_path(path):
            return FakeModel()

        def body(self, name):
            return self._body

    class FakeData:
        def __init__(self, model=None):
            self.qpos = np.zeros(9)
            self.ctrl = np.zeros(9)
            self.time = 0.0
            self.xmat = np.tile(np.eye(3).ravel(), (1, 1))
            self.xpos = np.zeros((1, 3))

    class FakeCam:
        def __init__(self):
            self.lookat = np.zeros(3)
            self.distance = 1.0
            self.azimuth = 0.0
            self.elevation = 0.0

    class FakeViewer:
        def __init__(self):
            self.cam = FakeCam()
            self.closed = False

        def is_running(self):
            return not self.closed

        def sync(self):
            pass

        def set_texts(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *e):
            return False

    viewer = FakeViewer()
    mj.MjModel = FakeModel
    mj.MjData = FakeData
    mj.mj_forward = lambda *a, **k: None
    mv = _types.ModuleType("mujoco.viewer")
    mv.launch_passive = lambda model, data: viewer
    sys.modules["mujoco.viewer"] = mv
    mj.viewer = mv

    tmp = tempfile.mkdtemp()
    P.OUT_DIR = tmp
    P.MEMORY_PATH = os.path.join(tmp, "sim_memory.json")
    P.INBOX_PATH = os.path.join(tmp, "next_instruction.txt")
    P.HEADLESS = False
    P.CUBES.clear()
    P.CUBES.update({
        "red": np.array([0.40, 0.00, 0.022]),
        "blue": np.array([0.37, 0.18, 0.022]),
        "green": np.array([0.37, -0.18, 0.022]),
        "cyan": np.array([0.37, 0.34, 0.022]),
        "purple": np.array([0.37, -0.34, 0.022]),
        "yellow": np.array([0.29, 0.00, 0.022]),
    })
    found = dict(P.CUBES)
    seen_instructions = []
    loop_stops = []

    P.brain.look_only = lambda model, data: (dict(found), np.zeros((8, 8, 3), np.uint8),
                                             np.zeros((8, 8)), np.zeros((8, 8)))
    P.brain.think = lambda ins, found_, img, Xw, Yw, memory_text="", zones=None: (
        seen_instructions.append(ins) or
        ([("red", np.array([0.25, 0.0, 0.022]))], "mock"))

    def fake_run_loop(model, data, v, stop_at_end=False):
        loop_stops.append(bool(stop_at_end))
        if not stop_at_end:
            v.closed = True       # 模拟最后一句结束后用户关窗口
        return False

    _orig_run_loop = P.run_loop
    P.run_loop = fake_run_loop
    P.look.see = lambda model, data: (found, None, {"rgb": None, "depth": None, "cam": None})
    P.look.detect_verbose = lambda *a, **k: {}
    P.grasp_pose.from_detection = lambda d: (np.zeros(3), np.eye(3), 0.0, True)

    old_argv = sys.argv
    try:
        sys.argv = ["pick_live.py", "把红色方块放到蓝色方块旁边；把它放到绿色方块旁边"]
        P.main()
    finally:
        sys.argv = old_argv
        P.run_loop = _orig_run_loop

    # 第一句原文、第二句里的「它」被记忆解析成红色
    assert seen_instructions == ["把红色方块放到蓝色方块旁边", "把红色放到绿色方块旁边"], seen_instructions
    # 第一句做完后不关窗口（stop_at_end=True），最后一句沿用老行为
    assert loop_stops == [True, False], loop_stops
    # 记忆已落盘：两条历史，last_moved=red
    m = sim_memory.SessionMemory(P.MEMORY_PATH)
    assert len(m.history) == 2, m.history
    assert m.last_moved == "red"
    assert m.history[0]["instruction"] == "把红色方块放到蓝色方块旁边"


def test_wait_for_instruction_reads_inbox():
    P = _import_pick_live_mocked()
    d = tempfile.mkdtemp()
    inbox = os.path.join(d, "next_instruction.txt")
    with open(inbox, "w", encoding="utf-8") as f:
        f.write("把黄色方块放到绿色方块旁边\n")

    class V:
        def is_running(self):
            return True

        def sync(self):
            pass

        def set_texts(self, *a, **k):
            pass

    got = P.wait_for_instruction(V(), inbox, poll=0.005)
    assert got == "把黄色方块放到绿色方块旁边"
    assert not os.path.exists(inbox)      # 取走后删除，不会重复执行


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print("共 %d 个用例全部通过" % len(tests))
