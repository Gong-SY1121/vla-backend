"""test_motion.py —— 大范围移动「关节空间规划 + 平滑执行」的纯逻辑测试（不需要 MuJoCo）。

覆盖：
  1. make_phases：两段大范围移动（伸向方块上方 / 平移搬运）变成 jmove，且后面紧跟
     要试跑验证的直线 move（垂直下降 / 下降放置）；直线段本身仍是 move
  2. _motion_seeds：腰转向目标方位 / 腰转+手腕反转两个种子算得对，且改了 qpos 会还原
  3. plan_joint_move 的选择逻辑：优先「跟随试跑通过 + 姿态不甩腕 + 路径高度够」里最近的那个，
     其次优先跟随试跑/姿态/路径高度；常规预位下不去时改用低空预位；没有候选解时返回 None
  3b. _ik_candidates：窄解区里固定种子不中时继续补抽随机种子
  4. _joint_path_min_z：关节插值路径上捏合点最低高度
  4b. _joint_path_orient_dev / _joint_path_peak_rates：路径上手掌握姿偏离与峰值线/角速度
  5. run_loop 执行 jmove：关节角从当前角平滑插值到规划解（无逐帧 IK、无跳变），
     并把紧随其后的 move 目标交给规划器做跟随试跑；关节变化大时按速度上限自动拉长时长
  6. _limit_joint_step：逐帧 IK 在奇异/限位处跳变时按每帧上限限幅，防止甩飞方块
  7. jmove 关节变化大时按时长限速（按峰值速度上限自动拉长阶段时长，含手掌线速度/角速度）
  8. 规划会避开「中途翻腕/甩腕 180°」的候选解，改选姿态平稳的；线速度超限会拉长搬运时长

运行：python tests/test_motion.py
"""
import os
import sys
import types

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "sim"))
sys.path.insert(0, os.path.join(ROOT, "tests"))

# ---- mock mujoco / egl_patch / look（同 test_grip / test_stack）----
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

import grasp_pose     # noqa: E402
import pick_live as P  # noqa: E402

FOUND = {
    "red":   np.array([0.40,  0.00, 0.022]),
    "blue":  np.array([0.37,  0.18, 0.022]),
    "green": np.array([0.37, -0.18, 0.022]),
}


# ---------- 1. make_phases 的 jmove / move 划分 ----------
def test_make_phases_joint_moves():
    pos, R = grasp_pose.grasp_pose(FOUND["red"], 0.0)
    drop = np.array([0.25, 0.0, 0.022])
    phases, _retry = P.make_phases([("red", drop)], {"red": (pos, R)})
    kinds = [(n, k) for n, _, k, _ in phases]
    names = [n for n, _ in kinds]
    i_pre = names.index("伸向 red 上方（高空转向）")
    i_down = names.index("垂直下降")
    i_lift = names.index("抬起")
    i_carry = names.index("平移搬运")
    i_put = names.index("下降放置")
    i_up = names.index("把手抬开")
    # 两段大范围移动改成 jmove；每段后面紧跟要试跑验证的直线 move
    assert kinds[i_pre][1] == "jmove" and kinds[i_down][1] == "move"
    assert kinds[i_carry][1] == "jmove" and kinds[i_put][1] == "move"
    # 直线段保持 move（不会变成关节插值）
    assert kinds[i_lift][1] == "move" and kinds[i_up][1] == "move"
    # jmove 的参数格式不变：(pos, R_des)
    pre_pos, pre_R = P._split_move_arg(phases[i_pre][3])
    carry_pos, carry_R = P._split_move_arg(phases[i_carry][3])
    assert np.allclose(pre_pos, FOUND["red"] + [0, 0, P.SAFE_H])
    assert np.allclose(pre_R, R)
    assert np.allclose(carry_pos, drop + [0, 0, P.SAFE_H])
    assert np.allclose(carry_R, P.R_DES)


# ---------- 2. _motion_seeds ----------
class _Body:
    id = 0


class _FakeModel:
    def body(self, name):
        return _Body()


class _FakeData:
    def __init__(self):
        self.qpos = np.zeros(9)
        self.ctrl = np.zeros(9)
        self.xmat = np.eye(3).reshape(1, 9)
        self.xpos = np.zeros((1, 3))


def test_motion_seeds_waist_rotation():
    model, data = _FakeModel(), _FakeData()
    q_cur = np.array([0.3, -0.3, 0.0, -1.6, 0.0, 1.6, 0.5])
    data.qpos[:7] = q_cur
    # 假的 pinch：捏合点方位角就等于第 0 个关节角
    orig_pinch = P.pinch
    P.pinch = lambda m, d: np.array([0.4 * np.cos(d.qpos[0]),
                                     0.4 * np.sin(d.qpos[0]), 0.2])
    try:
        target = np.array([0.0, 0.4, 0.222])          # 方位角 = +90°
        seeds = P._motion_seeds(model, data, q_cur, target)
    finally:
        P.pinch = orig_pinch
    assert len(seeds) == 3
    dth = np.pi / 2 - 0.3
    assert np.allclose(seeds[0], q_cur)
    assert abs(seeds[1][0] - np.pi / 2) < 1e-9 and seeds[1][6] == 0.5
    assert abs(seeds[2][0] - np.pi / 2) < 1e-9 and abs(seeds[2][6] - (0.5 - dth)) < 1e-9
    assert np.allclose(seeds[1][1:6], q_cur[1:6])
    # 算完把 data.qpos 还原成原来传进来的姿态
    assert np.allclose(data.qpos[:7], q_cur)
    # 角度折返：目标方位和当前方位差 350° 时按 -10° 走
    q2 = np.array([0.0, -0.3, 0.0, -1.6, 0.0, 1.6, 0.0])
    data.qpos[:7] = q2
    P.pinch = lambda m, d: np.array([0.4 * np.cos(d.qpos[0]),
                                     0.4 * np.sin(d.qpos[0]), 0.2])
    try:
        tgt = np.array([0.4 * np.cos(np.radians(350)), 0.4 * np.sin(np.radians(350)), 0.222])
        seeds = P._motion_seeds(model, data, q2, tgt)
    finally:
        P.pinch = orig_pinch
    assert abs(seeds[1][0] - np.radians(-10)) < 1e-9, seeds[1][0]


# ---------- 3. plan_joint_move 的选择逻辑 ----------
def _plan_with(monkeypatch_pairs, candidates, dev_map=None, follow=True):
    """注入假的 _ik_candidates / _joint_path_min_z / _joint_path_orient_dev / _track_ok
    测选择逻辑。dev_map 不给时姿态偏离按 0°（全通过）。"""
    orig = (P._ik_candidates, P._joint_path_min_z, P._joint_path_orient_dev, P._track_ok)
    z_map, f_map = monkeypatch_pairs
    calls = {"track": []}

    def fake_cands(model, data, target, R, q_cur, **kw):
        return list(candidates)

    def fake_minz(model, data, q_from, q_to, n=24):
        return z_map[id(q_to)]

    def fake_dev(model, data, q_from, q_to, R_from, R_des, n=24):
        return 0.0 if dev_map is None else dev_map[id(q_to)]

    def fake_track(model, data, q_start, target_pos, R_goal, n=50, max_step=0.15):
        calls["track"].append((id(q_start), np.asarray(target_pos, float).copy()))
        return f_map[id(q_start)]

    P._ik_candidates = fake_cands
    P._joint_path_min_z = fake_minz
    P._joint_path_orient_dev = fake_dev
    P._track_ok = fake_track
    try:
        q_out = P.plan_joint_move(_FakeModel(), _FakeData(), np.zeros(7),
                                  np.array([0.2, 0.0, 0.2]), P.R_DES,
                                  follow_pos=np.array([0.2, 0.0, 0.02]) if follow else None,
                                  follow_R=P.R_DES)
    finally:
        P._ik_candidates, P._joint_path_min_z, P._joint_path_orient_dev, P._track_ok = orig
    return q_out, calls


def test_plan_joint_move_prefers_verified_nearest():
    qa = np.full(7, 0.1)   # 离当前最近，但跟随试跑失败
    qb = np.full(7, 0.2)   # 次近，跟随通过且高度够 -> 应选它
    qc = np.full(7, 0.3)
    z = {id(qa): 0.2, id(qb): 0.2, id(qc): 0.2}
    f = {id(qa): False, id(qb): True, id(qc): True}
    q, calls = _plan_with((z, f), [qa, qb, qc])
    assert q is qb
    # 选到通过的解就停，不会把后面的候选都试跑一遍
    assert len(calls["track"]) == 2
    assert np.allclose(calls["track"][0][1], [0.2, 0.0, 0.02])


def test_plan_joint_move_fallbacks():
    # 没有「既过跟随又够高」的解时：优先保留过跟随试跑的（避免后面下降卡住）
    qa = np.full(7, 0.1)   # 跟随失败，但高度够
    qb = np.full(7, 0.2)   # 跟随通过，但路径高度不够
    q, _ = _plan_with(({id(qa): 0.2, id(qb): 0.05},
                       {id(qa): False, id(qb): True}), [qa, qb])
    assert q is qb
    # 都失败时选路径高度够的（比又低又卡住强）
    qa = np.full(7, 0.1)   # 跟随失败，高度够
    qb = np.full(7, 0.2)   # 跟随失败，高度不够
    q, _ = _plan_with(({id(qa): 0.2, id(qb): 0.02},
                       {id(qa): False, id(qb): False}), [qa, qb])
    assert q is qa
    # 没有候选解 -> None（执行时会退回逐帧 IK）
    q, calls = _plan_with(({}, {}), [])
    assert q is None and calls["track"] == []


def test_plan_joint_move_low_approach_fallback():
    """常规高空预位试跑失败时，自动改用低空预位再规划（近底座落点的走不通区兜底）。"""
    model, data = _FakeModel(), _FakeData()
    qa = np.full(7, 0.1)   # 高空预位候选：跟随失败
    qb = np.full(7, 0.2)   # 低空预位候选：跟随通过
    seen_z = []
    orig = (P._ik_candidates, P._joint_path_min_z, P._joint_path_orient_dev, P._track_ok)
    P._ik_candidates = lambda m, d, target, R, q_cur, **kw: (
        seen_z.append(float(target[2])), [qa] if target[2] > 0.16 else [qb])[1]
    P._joint_path_min_z = lambda m, d, q_from, q_to, n=24: 0.2
    P._joint_path_orient_dev = lambda m, d, q_from, q_to, R_from, R_des, n=24: 0.0
    P._track_ok = lambda m, d, q_start, target_pos, R_goal, n=50, max_step=0.15: q_start is qb
    try:
        q = P.plan_joint_move(model, data, np.zeros(7), np.array([0.2, 0.0, 0.22]), P.R_DES,
                              follow_pos=np.array([0.2, 0.0, 0.02]), follow_R=P.R_DES)
    finally:
        P._ik_candidates, P._joint_path_min_z, P._joint_path_orient_dev, P._track_ok = orig
    assert q is qb
    assert seen_z == [0.22, P.LOW_APPROACH_Z], seen_z


def test_ik_candidates_keeps_searching_when_hard():
    """固定种子一个都不中（窄解区）时，会继续补抽随机种子直到找到解；找不到就返回空。"""
    model = _FakeModel()
    model.jnt_range = np.array([[-2.9, 2.9]] * 7, float)
    data = _FakeData()
    orig = (P._ik_solve, P._motion_seeds, P.pinch)
    P.pinch = lambda m, d: np.zeros(3)
    P._motion_seeds = lambda m, d, q_cur, target: [np.zeros(7)] * 3
    calls = {"n": 0}

    def fake_ik(m, d, target, R_des, q_start, iters=200):
        calls["n"] += 1
        # 前 11 个固定种子全不收敛；之后随机种子只有 q_start[0] > 0.999 才收敛
        if calls["n"] > 11 and float(q_start[0]) > 0.999:
            return np.array([0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]), True, 1e-5, 1e-5
        return np.zeros(7), False, 1.0, 1.0

    P._ik_solve = fake_ik
    try:
        out = P._ik_candidates(model, data, np.array([0.2, 0.0, 0.2]), P.R_DES,
                               np.zeros(7), n_random=2, keep=1, max_random=40)
    finally:
        P._ik_solve, P._motion_seeds, P.pinch = orig
    assert len(out) == 1 and np.allclose(out[0], [0.5, 0, 0, 0, 0, 0, 0])
    assert calls["n"] > 11        # 确实补抽了随机种子
    # 怎么抽都解不出来 -> 返回空列表（不会死循环）
    orig = (P._ik_solve, P._motion_seeds, P.pinch)
    P.pinch = lambda m, d: np.zeros(3)
    P._motion_seeds = lambda m, d, q_cur, target: [np.zeros(7)] * 3
    P._ik_solve = lambda *a, **k: (np.zeros(7), False, 1.0, 1.0)
    try:
        out = P._ik_candidates(model, data, np.array([0.2, 0.0, 0.2]), P.R_DES,
                               np.zeros(7), n_random=2, keep=1, max_random=5)
    finally:
        P._ik_solve, P._motion_seeds, P.pinch = orig
    assert out == []


# ---------- 4. _joint_path_min_z ----------
def test_joint_path_min_z():
    model, data = _FakeModel(), _FakeData()
    orig = P._hand_pose
    # 假 FK：捏合点高度直接等于第 0 个关节角
    P._hand_pose = lambda m, d, q: (np.array([0.3, 0.0, float(q[0])]), np.eye(3))
    try:
        q0 = np.zeros(7); q0[0] = 0.20
        q1 = np.zeros(7); q1[0] = 0.00
        zmin = P._joint_path_min_z(model, data, q0, q1, n=20)
    finally:
        P._hand_pose = orig
    # 余弦插值两端慢中间快：最低点在接近终点处，但 n 个采样不取端点 -> 0 < zmin < 0.02
    assert 0.0 < zmin < 0.02, zmin
    # 起始和终点一样高 -> 最低就是那个高度
    orig = P._hand_pose
    P._hand_pose = lambda m, d, q: (np.array([0.3, 0.0, 0.15 + 0.1 * q[1]]), np.eye(3))
    try:
        za = np.zeros(7)
        zb = np.zeros(7)
        assert abs(P._joint_path_min_z(model, data, za, zb, n=10) - 0.15) < 1e-9
    finally:
        P._hand_pose = orig


def test_plan_joint_move_avoids_wrist_flip():
    """最近候选解路径上手掌会翻/甩 180°，应跳过它，改选姿态平稳的次近解。"""
    qa = np.full(7, 0.1)   # 最近，但中途甩腕 179°
    qb = np.full(7, 0.2)   # 次近，姿态平稳
    qc = np.full(7, 0.3)
    q, calls = _plan_with(({id(qa): 0.2, id(qb): 0.2, id(qc): 0.2},
                           {id(qa): True, id(qb): True, id(qc): True}),
                          [qa, qb, qc],
                          dev_map={id(qa): 179.0, id(qb): 12.0, id(qc): 5.0})
    assert q is qb
    assert len(calls["track"]) == 2          # 选到 qb 就停，不会再试 qc
    # 全都不平稳时也不能直接放弃：仍按「跟随 > 姿态 > 高度 > 距离」挑兜底解
    q, _ = _plan_with(({id(qa): 0.2, id(qb): 0.2}, {id(qa): True, id(qb): True}),
                      [qa, qb], dev_map={id(qa): 170.0, id(qb): 80.0})
    assert q is qb
    # 姿态平稳但跟随失败 vs 跟随通过但姿态差（都超阈值）：优先跟随通过（后续下降不能卡）
    q, _ = _plan_with(({id(qa): 0.2, id(qb): 0.2}, {id(qa): True, id(qb): False}),
                      [qa, qb],
                      dev_map={id(qa): 170.0, id(qb): 0.0},
                      follow=True)
    # qa: follow ok、姿态差；qb: follow 差、姿态好 -> 先看 follow -> 选 qa
    assert q is qa


def test_joint_path_orient_and_rates():
    """_joint_path_orient_dev / _joint_path_peak_rates：用假 FK 验证偏离角度和峰值速率。"""
    model, data = _FakeModel(), _FakeData()
    orig = P._hand_pose

    def Rz(a):
        c, s_ = np.cos(a), np.sin(a)
        return np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]])

    # 假 FK：捏合点 x = q[1] 米（q[0] 是每单位 1 米…这里用 0.1*q[1]），手掌绕 z 转 q[0] 弧度
    P._hand_pose = lambda m, d, q: (np.array([0.1 * float(q[1]), 0.0, 0.15]), Rz(float(q[0])))
    try:
        q0 = np.zeros(7)
        q1 = np.zeros(7); q1[0] = np.radians(40.0); q1[1] = 1.0
        # 期望姿态插值就是绕 z 从 0 到 40°：实际路径完全吻合 -> 偏离 0
        dev = P._joint_path_orient_dev(model, data, q0, q1, Rz(0.0), Rz(np.radians(40.0)), n=10)
        assert dev < 1e-6, dev
        # 目标姿态和起点一样（不转）：路径中途却转到 40° -> 最大偏离 = 40°
        dev = P._joint_path_orient_dev(model, data, q0, q1, Rz(0.0), Rz(0.0), n=20)
        assert abs(dev - 40.0) < 0.5, dev
        v_ps, w_ps = P._joint_path_peak_rates(model, data, q0, q1, n=20)
        assert abs(v_ps - 0.1) < 1e-6, v_ps                 # 进度走满 1 时捏合点挪 0.1m
        assert abs(w_ps - np.radians(40.0)) < 0.02, w_ps   # 进度走满 1 时手掌转 40°
    finally:
        P._hand_pose = orig


# ---------- 5. run_loop 执行 jmove ----------
class _Opt:
    timestep = 0.002


class _LoopModel:
    opt = _Opt()
    nv = 9

    def body(self, name):
        return _Body()


class _LoopData:
    def __init__(self):
        self.qpos = np.zeros(9)
        self.ctrl = np.zeros(9)
        self.ctrl[7] = 255.0
        self.time = 0.0
        self.xmat = np.eye(3).reshape(1, 9)
        self.xpos = np.zeros((1, 3))


class _FakeViewer:
    def __init__(self, max_frames=80):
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


def test_run_loop_jmove_interpolates_joints():
    model, data = _LoopModel(), _LoopData()
    viewer = _FakeViewer()
    mj = sys.modules["mujoco"]

    recorded = []
    state = {"marker": np.full(7, -1.0)}

    orig_mj_step = mj.mj_step
    orig_sleep = P.time.sleep
    orig_pinch = P.pinch
    orig_plan = P.plan_joint_move
    orig_minz = P._joint_path_min_z
    orig_solve = P.solve_ik
    orig_phases, orig_retry = P.PHASES, P.RETRY_TO
    orig_status = P.STATUS_FILE
    try:
        prev_time = data.time

        def fake_step(m, d):
            recorded.append(d.ctrl[:7].copy())
            d.time += _Opt.timestep

        mj.mj_step = fake_step
        P.time.sleep = lambda s: None
        P.pinch = lambda m, d: np.zeros(3)
        P.STATUS_FILE = ""
        os.environ.pop("SIM_WATCH", None)
        P._joint_path_min_z = lambda m, d, a, b, n=24: 0.2

        plan_calls = []
        q_goal = np.full(7, 0.4)

        def fake_plan(m, d, q_cur, target_pos, R_des, follow_pos=None, follow_R=None):
            plan_calls.append((np.asarray(q_cur, float).copy(),
                               np.asarray(target_pos, float).copy(),
                               np.asarray(R_des, float).copy(),
                               None if follow_pos is None else np.asarray(follow_pos, float).copy()))
            return q_goal

        P.plan_joint_move = fake_plan

        def fake_solve(m, d, target, R_des=None, iters=300, lam=0.02):
            return state["marker"].copy()

        P.solve_ik = fake_solve
        P.PHASES = [
            ("平移搬运", 0.6, "jmove", (np.array([0.3, 0.0, 0.22]), P.R_DES)),
            ("下降放置", 0.2, "move", (np.array([0.3, 0.0, 0.024]), P.R_DES)),
            ("结束", 99999.0, "hold", None),
        ]
        P.RETRY_TO = {}
        failed = P.run_loop(model, data, viewer, stop_at_end=False)
        assert failed is False
    finally:
        mj.mj_step = orig_mj_step
        P.time.sleep = orig_sleep
        P.pinch = orig_pinch
        P.plan_joint_move = orig_plan
        P._joint_path_min_z = orig_minz
        P.solve_ik = orig_solve
        P.PHASES, P.RETRY_TO = orig_phases, orig_retry
        P.STATUS_FILE = orig_status

    # 规划被调用一次，且把紧随其后的「下降放置」目标交给它做跟随试跑
    assert len(plan_calls) == 1
    assert np.allclose(plan_calls[0][0], np.zeros(7))          # 起点 = 当前关节角
    assert np.allclose(plan_calls[0][1], [0.3, 0.0, 0.22])
    assert np.allclose(plan_calls[0][3], [0.3, 0.0, 0.024])

    arr = np.array(recorded)
    # jmove 阶段 0.6s / 20ms = 前 300 帧：7 个关节一起从 0 平滑升到 0.4；
    # 单步变化很小（不会跳变）
    jm = arr[:300]
    assert np.all((jm >= 0.0) & (jm <= 0.4 + 1e-12))
    assert np.all(np.diff(jm[:, 0]) >= -1e-12)                 # 单调升
    assert abs(jm[-1][0] - 0.4) < 2e-3                         # 接近规划解（最后一帧略小于 1）
    assert np.allclose(jm, jm[:, :1])                          # 7 关节同步插值
    assert np.max(np.diff(jm, axis=0)) < 0.05                  # 单步变化很小，没有跳变
    # 进入「下降放置」后 ctrl[:7] 来自逐帧 IK（marker）；第一帧被限幅、随后到达 marker
    late = arr[300:]
    assert len(late) > 0 and np.allclose(late[-1], state["marker"])


def test_limit_joint_step_clamps():
    """_limit_joint_step：小变化原样通过，大跳变按 max_step 限幅并报告。"""
    q_prev = np.zeros(7)
    q_small = np.full(7, 0.1)
    q_out, clamped = P._limit_joint_step(q_small, q_prev)
    assert not clamped and np.allclose(q_out, q_small)
    q_big = np.array([5.0, -3.0, 0.0, 0.4, 0.0, 0.0, 0.0])
    q_out, clamped = P._limit_joint_step(q_big, q_prev, max_step=0.35)
    assert clamped
    assert np.allclose(q_out, [0.35, -0.35, 0.0, 0.35, 0.0, 0.0, 0.0])
    # 多次限幅后能逐步逼近目标（不会卡死不动）
    q_out2, cl2 = P._limit_joint_step(q_big, q_out, max_step=0.35)
    assert cl2 and q_out2[0] > q_out[0] and q_out2[1] < q_out[1]


def test_run_loop_jmove_extends_duration_for_big_move():
    """关节变化大时 jmove 自动拉长时长，按峰值速度上限限速（不再 1.8s 猛甩 4 rad）。"""
    model, data = _LoopModel(), _LoopData()
    viewer = _FakeViewer(max_frames=140)
    mj = sys.modules["mujoco"]
    recorded = []
    state = {"marker": np.full(7, 9.0)}
    orig_mj_step = mj.mj_step
    orig_sleep = P.time.sleep
    orig_pinch = P.pinch
    orig_plan = P.plan_joint_move
    orig_minz = P._joint_path_min_z
    orig_solve = P.solve_ik
    orig_phases, orig_retry = P.PHASES, P.RETRY_TO
    orig_status = P.STATUS_FILE
    try:
        def fake_step(m, d):
            recorded.append(d.ctrl[:7].copy())
            d.time += _Opt.timestep

        mj.mj_step = fake_step
        P.time.sleep = lambda s: None
        P.pinch = lambda m, d: np.zeros(3)
        P.STATUS_FILE = ""
        os.environ.pop("SIM_WATCH", None)
        P._joint_path_min_z = lambda m, d, a, b, n=24: 0.2
        P.plan_joint_move = lambda m, d, q_cur, target_pos, R_des, follow_pos=None, follow_R=None: \
            np.full(7, 2.0)
        P.solve_ik = lambda m, d, target, R_des=None, iters=300, lam=0.02: state["marker"].copy()
        P.PHASES = [
            ("平移搬运", 0.6, "jmove", (np.array([0.3, 0.0, 0.22]), P.R_DES)),
            ("下降放置", 0.2, "move", (np.array([0.3, 0.0, 0.024]), P.R_DES)),
            ("结束", 99999.0, "hold", None),
        ]
        P.RETRY_TO = {}
        P.run_loop(model, data, viewer, stop_at_end=False)
    finally:
        mj.mj_step = orig_mj_step
        P.time.sleep = orig_sleep
        P.pinch = orig_pinch
        P.plan_joint_move = orig_plan
        P._joint_path_min_z = orig_minz
        P.solve_ik = orig_solve
        P.PHASES, P.RETRY_TO = orig_phases, orig_retry
        P.STATUS_FILE = orig_status

    arr = np.array(recorded)
    # 2.0 rad 按 JMOVE_MAX_SPEED=1.5 rad/s 余弦限速至少需要 2*π/2/1.5 ≈ 2.09s = 105 帧
    need_frames = int(2.0 * (0.5 * np.pi) / P.JMOVE_MAX_SPEED / _Opt.timestep)
    jm = arr[:need_frames]
    # 原定 0.6s（30 帧）时早就切到 move 了；现在前 30 帧之后仍在关节插值
    assert not np.allclose(jm[40], state["marker"])
    assert np.all(np.diff(jm[:, 0]) >= -1e-12)
    assert np.max(np.diff(jm, axis=0)) < 0.05
    # 拉长后的时长内能到达规划解，然后才切到下一阶段
    assert arr[need_frames - 1][0] > 1.9
    marker_idx = np.where(np.all(np.isclose(arr, state["marker"], atol=1e-9), axis=1))[0]
    assert len(marker_idx) == 0 or marker_idx[0] >= need_frames - 1


def test_run_loop_jmove_fallback_to_ik():
    """规划失败（plan_joint_move 返回 None）时退回逐帧 IK，不卡死。"""
    model, data = _LoopModel(), _LoopData()
    viewer = _FakeViewer(max_frames=40)
    mj = sys.modules["mujoco"]
    orig_mj_step = mj.mj_step
    orig_sleep = P.time.sleep
    orig_pinch = P.pinch
    orig_plan = P.plan_joint_move
    orig_minz = P._joint_path_min_z
    orig_solve = P.solve_ik
    orig_phases, orig_retry = P.PHASES, P.RETRY_TO
    orig_status = P.STATUS_FILE
    try:
        def fake_step(m, d):
            d.time += _Opt.timestep

        mj.mj_step = fake_step
        P.time.sleep = lambda s: None
        P.pinch = lambda m, d: np.zeros(3)
        P.STATUS_FILE = ""
        os.environ.pop("SIM_WATCH", None)
        P._joint_path_min_z = lambda m, d, a, b, n=24: 0.2
        P.plan_joint_move = lambda *a, **k: None

        solved = []

        def fake_solve(m, d, target, R_des=None, iters=300, lam=0.02):
            solved.append(np.asarray(target, float).copy())
            return np.full(7, 0.25)

        P.solve_ik = fake_solve
        P.PHASES = [("平移搬运", 0.4, "jmove", (np.array([0.3, 0.0, 0.22]), P.R_DES)),
                    ("结束", 99999.0, "hold", None)]
        P.RETRY_TO = {}
        P.run_loop(model, data, viewer, stop_at_end=False)
        assert len(solved) > 0
        assert np.allclose(data.ctrl[:7], 0.25)               # 兜底情况也在动
    finally:
        mj.mj_step = orig_mj_step
        P.time.sleep = orig_sleep
        P.pinch = orig_pinch
        P.plan_joint_move = orig_plan
        P._joint_path_min_z = orig_minz
        P.solve_ik = orig_solve
        P.PHASES, P.RETRY_TO = orig_phases, orig_retry
        P.STATUS_FILE = orig_status


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print("共 %d 个用例全部通过" % len(tests))
