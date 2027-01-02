# pick_live.py —— 实时窗口版：先拍一张俯视照片认出方块位置，再让"大脑"决定搬哪块、
#                 放到哪，最后按任务表逐个搬走。
#
# 用法（在 vla-backend 环境、sim 目录下）：
#     bash scripts/pick_live.sh                    <- 推荐，环境变量都配好了
#     bash scripts/pick_live.sh "把红色和蓝色方块搬到左边"   <- 也可以临时换一句指令
#     bash scripts/pick_live.sh "把红色放到蓝色旁边；把黄色放到红色左边"  <- 连续多句（；分隔或分多个参数）
#     bash scripts/pick_live.sh --session "第一句"   <- 会话模式：做完一句后可继续输入下一句
# 或者：
#     python pick_live.py
#
# 说明：这个脚本用 launch_passive 开窗口，自己在循环里 mj_step 推进物理、
#       每一步算 IK 写进 ctrl，所以窗口里的机械臂是真的在自己动。
#       开窗之前：look.py 拍一张俯视照片认出六个方块在哪；brain.py 把照片和指令交给
#       视觉模型（没配 API Key 就自动用规则版），拿到"搬哪块、放到哪"的任务表。
#       所以本目录（sim/）下需要：pick_live.py、brain.py、look.py、egl_patch.py、
#       assets/franka_emika_panda/（模型）；启动仍用 scripts/pick_live.sh。

import os
import sys
import json
import math
import time
import numpy as np
import look
import brain
import grasp_pose
import sim_memory
import mujoco
# 注意：不在这里 import mujoco.viewer。
# 它一 import 就会加载 GLFW（弹窗用的库），无窗口模式下懒得碰它，避免 WSLg 图形栈再崩。

# 本文件所在目录（sim/）与项目根目录
SIM_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SIM_DIR)
OUT_DIR = os.path.join(PROJECT_ROOT, "outputs")      # 生成的图片统一放这里
os.makedirs(OUT_DIR, exist_ok=True)
MEMORY_PATH = os.path.join(PROJECT_ROOT, "data", "logs", "sim_memory.json")  # 会话记忆（已 gitignore）
INBOX_PATH = os.path.join(OUT_DIR, "next_instruction.txt")                   # 会话模式收下一句的"收件箱"
# 默认场景 my_scene.xml（方块自带 yaw 旋转）；设环境变量 SIM_MODEL 可换场景（my_scene_yaw.xml 是兼容别名）。
# 相对路径依次按 当前目录 / 项目根 / sim 目录 去找，避免 cd 到 sim 后对不上。
def _resolve_model():
    m = os.environ.get("SIM_MODEL", "").strip()
    if not m:
        return os.path.join(SIM_DIR, "assets", "franka_emika_panda", "my_scene.xml")
    if os.path.isabs(m) and os.path.exists(m):
        return m
    for base in (os.getcwd(), PROJECT_ROOT, SIM_DIR):
        cand = os.path.abspath(os.path.join(base, m))
        if os.path.exists(cand):
            return cand
    return m

MODEL_PATH = _resolve_model()

# ---------- 可选：把进度写进一个小文件，给网页/后端看 ----------
# 由后端启动时会设环境变量 SIM_STATUS_FILE 指向一个 json 文件；不设就啥也不写，
# 手动 bash pick_live.sh 时和以前完全一样。
STATUS_FILE = os.environ.get("SIM_STATUS_FILE", "")

# ---------- 无窗口模式（网页触发时用）----------
# 实测：从网页/后端触发时弹 MuJoCo 窗口，WSLg 图形栈会崩（整个 WSL 会话退出，Windows 报 0xC00000FD）。
# 所以后端触发（有 SIM_STATUS_FILE）并且没特别要求（SIM_SHOW_WINDOW != 1）时，不创建窗口，
# 只跑物理、照常把进度写进状态文件；手动 bash pick_live.sh 时 STATUS_FILE 为空 → 照常弹窗。
HEADLESS = bool(STATUS_FILE) and os.environ.get("SIM_SHOW_WINDOW", "") != "1"


def set_status(**kw):
    """更新状态文件。写法是"先写临时文件再改名"，别人不会读到写了一半的内容。
    写文件失败也不算错——绝不能因为状态写不进去就把机械臂弄停。"""
    if not STATUS_FILE:
        return
    try:
        old = {}
        if os.path.exists(STATUS_FILE):
            try:
                with open(STATUS_FILE, encoding="utf-8") as f:
                    old = json.load(f)
            except Exception:
                old = {}
        old.update(kw)
        tmp = STATUS_FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(old, f, ensure_ascii=False)
        os.replace(tmp, STATUS_FILE)
    except Exception:
        pass


def report_phase(phase_i):
    """每进入一个新阶段就报一次进度：阶段名 + 百分比；最后一个阶段=全部搬完"""
    n = len(PHASES) - 1                       # 最后一个是"结束（拖动鼠标看看）"
    last = phase_i >= n
    set_status(state="done" if last else "running",
               stage=PHASES[phase_i][0],
               progress=round(min(phase_i / max(n, 1), 1.0), 3),
               message="全部搬完了，窗口留着给你拖动查看" if last else "")

# ---------- 参数 ----------
TIP = 0.103                     # 手腕到手指间的距离（米）
# 夹爪夹持力：actuator8 是按「腱长度」做比例伺服，刚度 = 100*K_GRIP（N/m）。
# 夹 44mm 方块时两指各张开约 20.5mm，单指法向力 ≈ 0.5*100*K_GRIP*0.0205 ≈ K_GRIP N，
# 两指合计 ≈ 2*K_GRIP N（方块重量只有 ~0.83N）。之前 K=10 时单指仅 ~10N，
# 搬运/高空转向时方块容易打滑掉落；提到 20（单指 ~20N、两指 ~41N）。
# 想再调大可直接设环境变量，例如 SIM_GRIP=30 bash sim/scripts/pick_live.sh
try:
    K_GRIP = max(1.0, float(os.environ.get("SIM_GRIP", "20")))
except ValueError:
    K_GRIP = 20.0
HOME = np.array([0.0, -0.3, 0.0, -1.6, 0.0, 1.6, 0.785])   # 机械臂初始姿态

# 一句话指令：给"大脑"听的话。命令行里另外写一句（bash pick_live.sh "..."）可以临时覆盖。
INSTRUCTION = "把红色和蓝色的方块搬到桌子上空着的地方，一个放左边一个放右边"

# 六个方块的中心坐标（和 my_scene.xml 里各 cube 的 pos 一致；都在桌面中间，两个桌角留给红/蓝区域）
CUBES = {
    "red":    np.array([0.40,  0.00, 0.022]),
    "blue":   np.array([0.35,  0.17, 0.022]),
    "green":  np.array([0.35, -0.17, 0.022]),
    "cyan":   np.array([0.27,  0.17, 0.022]),
    "purple": np.array([0.27, -0.17, 0.022]),
    "yellow": np.array([0.27,  0.00, 0.022]),
}

# ---------- 搬运任务表：想搬哪几块、各自放到哪 ----------
# 每项 = (颜色, 落点坐标)。落点都选桌上空位，彼此至少隔 12cm，别撞到别的方块。
# 启动时这个表会被大脑给的新任务表替换；大脑没给出任务时才沿用下面这张（备用）。
TASKS = [
    ("red",    np.array([0.21,  0.10, 0.022])),
    ("yellow", np.array([0.42,  0.11, 0.022])),
    ("blue",   np.array([0.21, -0.10, 0.022])),
]


# 期望的手掌姿态：指尖朝下(z -> -z)，两指沿 y 方向开合(y -> +y)
R_DES = np.array([[-1.0, 0.0, 0.0],
                  [0.0, 1.0, 0.0],
                  [0.0, 0.0, -1.0]])

MAX_RETRY = 2                  # 抓空时最多自动重试几次
GRASP_DZ = 0.002               # 抓取时捏合中心比物体中心高多少（2mm：让指尖垫夹在方块高度正中，全接触、受力对称）
SAFE_H = 0.20                  # 高空转移/转动姿态的安全高度（捏合中心相对物体中心抬高多少）



# ---------- 工具函数 ----------
def pinch(model, data):
    """两指捏合中心在世界坐标系里的位置，指尖位置"""
    z_axis = data.xmat[model.body("hand").id].reshape(3, 3)[:, 2]
    return data.xpos[model.body("hand").id] + TIP * z_axis


def _ik_solve(model, data, target, R_des=None, q_start=None, iters=300, lam=0.02):
    """阻尼最小二乘 IK 的单次求解，返回 (q_sol, 是否收敛, 位置误差m, 姿态误差rad)。
    q_start 给定时从它开始迭代（默认从 data.qpos 当前关节角开始）；算完把 data.qpos 还原。"""
    if R_des is None:
        R_des = R_DES
    R_des = np.asarray(R_des, float).reshape(3, 3)
    target = np.asarray(target, float)
    lo, hi = model.jnt_range[:7, 0], model.jnt_range[:7, 1]
    q_keep = data.qpos[:7].copy()#保存初始姿态
    if q_start is not None:
        data.qpos[:7] = np.clip(np.asarray(q_start, float).reshape(7), lo, hi)

    jp = np.zeros((3, model.nv))#位置雅可比
    jr = np.zeros((3, model.nv))#姿态雅可比

    # 迭代求解
    for _ in range(iters):
        mujoco.mj_kinematics(model, data)#更新机械臂位置和姿态
        mujoco.mj_comPos(model, data)#更新机械臂中心位置
        p = pinch(model, data)#指尖位置
        ep = target - p#位置误差
        R = data.xmat[model.body("hand").id].reshape(3, 3)#手掌姿态

        Re = R_des @ R.T#期望手掌姿态误差
        er = 0.5 * np.array([Re[2, 1] - Re[1, 2],
                             Re[0, 2] - Re[2, 0],
                             Re[1, 0] - Re[0, 1]])

        # 位置+姿态误差都小于阈值，认为收敛
        if np.linalg.norm(ep) < 5e-4 and np.linalg.norm(er) < 5e-3:
            break

        # 计算雅可比矩阵
        mujoco.mj_jac(model, data, jp, jr, p, model.body("hand").id)
        J = np.vstack([jp[:, :7], jr[:, :7]])
        e = np.concatenate([ep, er])
        dq = J.T @ np.linalg.solve(J @ J.T + lam ** 2 * np.eye(6), e)
        data.qpos[:7] = np.clip(data.qpos[:7] + 0.4 * dq, lo, hi)
    q_sol = data.qpos[:7].copy()

    # 用最终关节角再算一次残差，判断这次求解算不算收敛
    data.qpos[:7] = q_sol
    mujoco.mj_kinematics(model, data)
    ep_m = float(np.linalg.norm(target - pinch(model, data)))
    R_end = data.xmat[model.body("hand").id].reshape(3, 3)
    Re = R_des @ R_end.T
    er_m = float(np.linalg.norm(0.5 * np.array([Re[2, 1] - Re[1, 2],
                                                Re[0, 2] - Re[2, 0],
                                                Re[1, 0] - Re[0, 1]])))
    ok = ep_m < 6e-4 and er_m < 6e-3

    data.qpos[:7] = q_keep
    mujoco.mj_kinematics(model, data)
    return q_sol, ok, ep_m, er_m


def solve_ik(model, data, target, R_des=None, iters=300, lam=0.02):
    """数值 IK（位置+姿态 6 维阻尼最小二乘）
    只负责算出 7 个关节的目标角，算完把 data.qpos 还原，不改物理状态。
    R_des 缺省用模块级 R_DES（指尖垂直向下、两指沿 y 开合）；给矩阵则按该姿态抓。
    """
    q_sol, _ok, _ep, _er = _ik_solve(model, data, target, R_des, None, iters, lam)
    return q_sol


# ---------- 大范围移动的关节空间规划 ----------
# 为什么要有这一层：
#   远端两个桌角在机械臂身后（x<0），从桌面中间搬过去时路径会贴着底座绕过去。
#   以前的「大范围移动」是每一帧都用上一帧关节角当种子做一次局部 IK —— 在这种路线上
#   经常卡在关节限位/奇异位：姿态误差能到 90° 以上、关节指令一帧跳好几弧度，
#   手里夹着的方块就会被甩脱，或者下降时夹爪歪着/偏着去夹（看起来像"没抓在方块中心"）。
# 现在「伸向方块上方」「平移搬运」这两段大范围移动改成：
#   1) 规划：多组种子求 IK，过滤贴死限位的解；再用紧接着的那段垂直下降/放置试跑一遍
#      （能连续跟踪才算数），还要求关节插值路径上捏合点不能太低；
#   2) 执行：直接在关节空间从当前关节角平滑插到规划解 —— 不再逐帧 IK，彻底没有跳变。
# 垂直下降/抬起/放置这些短直线段仍保留逐帧 IK 跟踪笛卡尔直线（贴得准）。
GRASP_CLEAR_Z = 0.10     # 关节空间移动时捏合点离桌面最低多少米（手里方块底面≥7.6cm，离桌面方块顶还有余量）
LOW_APPROACH_Z = 0.12    # 常规高空预位下不去时的备用预位高度（捏合点绝对 z，仍比桌面方块顶高 7.6cm）
IK_LIMIT_MARGIN = 0.01   # 规划解离关节限位至少留 0.01 rad，避免贴着限位导致后面走不动
TRACK_MAX_STEP = 0.15    # 试跑跟踪时单帧允许的最大关节变化（rad）
ORIENT_MAX_DEV = 35.0    # 关节插值路径上手掌姿态最多偏离「起点→目标姿态插值」多少度（防中途甩腕/翻腕把方块扭掉）
JMOVE_MAX_SPEED = 1.5    # 关节空间移动时单个关节的峰值速度上限（rad/s）；变化大时自动拉长时长
JMOVE_V_MAX = 0.50       # 关节空间移动时捏合点峰值线速度上限（m/s）；搬着方块平移别太快
JMOVE_W_MAX = 1.60       # 关节空间移动时手掌峰值角速度上限（rad/s ≈ 92°/s）；别让手腕转太快把方块拧脱
MOVE_MAX_STEP = 0.35     # 逐帧 IK 兜底/直线段每帧允许的最大关节指令变化（rad），防奇异跳变甩飞方块
DROP_DZ_TOL = 0.020      # 夹着方块时，方块中心比「捏合点 - GRASP_DZ」低超过这么多米 -> 判为从夹爪滑落
DROP_XY_TOL = 0.035      # 方块中心水平偏离捏合点超过这么多米 -> 判为脱手
SLIP_DZ_TOL = 0.004      # 夹着方块走的时候，方块相对捏合点下沉/侧偏超过这么多米就先报「滑移」预警
SLIP_XY_TOL = 0.006

# 搬运阶段里要监视「方块还在不在夹爪里」的阶段名
DROP_WATCH_PHASES = ("抬起", "平移搬运", "下降放置")
SLIP_WATCH_PHASES = ("抬起", "平移搬运")   # 这两个阶段方块是悬空的，稍微一滑就是真滑了


def _cube_drop_check(model, data, color, pinch_p):
    """对比被夹方块的实际位置和捏合点，判断它是否已经从夹爪滑落/脱手。

    返回 (是否掉落, 方块 z, 垂直差 dz, 水平差 dxy)：
      - 正常夹着搬运时方块中心就在捏合点正下方 GRASP_DZ（2mm），dz ≈ 2mm、dxy ≈ 0；
      - 方块滑落到桌上时 dz 会拉大到十几厘米；被甩到旁边时 dxy 变大。
    找不到 cube_<颜色> body（mock 或旧场景）时恒返回不掉落，不影响原流程。"""
    try:
        bid = int(model.body("cube_" + str(color)).id)
        cp = np.asarray(data.xpos[bid], float).reshape(3).copy()
    except Exception:
        return False, 0.0, 0.0, 0.0
    pp = np.asarray(pinch_p, float).reshape(3)
    dz = float(pp[2] - cp[2])
    dxy = float(np.hypot(pp[0] - cp[0], pp[1] - cp[1]))
    dropped = (dz > GRASP_DZ + DROP_DZ_TOL) or (dxy > DROP_XY_TOL)
    return dropped, float(cp[2]), dz, dxy


def _hand_pose(model, data, q):
    """给定 7 个关节角，返回 (捏合点世界坐标, 手掌姿态矩阵)；算完把 data.qpos 还原。"""
    q_keep = data.qpos[:7].copy()
    data.qpos[:7] = np.asarray(q, float).reshape(7)
    mujoco.mj_kinematics(model, data)
    p = np.asarray(pinch(model, data), float).copy()
    R = np.asarray(data.xmat[model.body("hand").id].reshape(3, 3), float).copy()
    data.qpos[:7] = q_keep
    mujoco.mj_kinematics(model, data)
    return p, R


def _angle_wrap(a):
    """把角度折到 (-pi, pi]。"""
    return (float(a) + np.pi) % (2.0 * np.pi) - np.pi


def _motion_seeds(model, data, q_cur, target_pos):
    """大范围移动的 3 个基础种子：当前姿态；把腰转向目标方位；腰转 + 手腕反着转
    （手臂整体转到目标方位时，手腕反转让手掌 yaw 尽量不变）。"""
    q_cur = np.asarray(q_cur, float).reshape(7)
    target_pos = np.asarray(target_pos, float).reshape(3)
    p_cur, _ = _hand_pose(model, data, q_cur)
    dth = _angle_wrap(np.arctan2(target_pos[1], target_pos[0])
                      - np.arctan2(p_cur[1], p_cur[0]))
    waist = q_cur.copy()
    waist[0] += dth
    waist_yaw = q_cur.copy()
    waist_yaw[0] += dth
    waist_yaw[6] -= dth
    return [q_cur, waist, waist_yaw]


def _ik_candidates(model, data, target_pos, R_des, q_cur, n_random=12, keep=8, max_random=80):
    """多组种子求 IK，返回一串已收敛且不贴关节限位的解（按离 q_cur 的关节距离从近到远）。
    先试固定的一批种子（当前姿态 / 腰转 / 腰转+腕转 / 加噪 / n_random 个随机）；
    如果目标点落在窄解区（比如靠底座的一片死区），这批固定种子可能一个都不中，
    再补抽随机种子直到凑够 keep 个或抽满 max_random 次。"""
    lo, hi = model.jnt_range[:7, 0], model.jnt_range[:7, 1]
    rng = np.random.default_rng(20260101)   # 固定种子：同样场景每次规划结果一致，便于复现
    bases = _motion_seeds(model, data, q_cur, target_pos)
    seeds = list(bases)
    for sig in (0.3, 0.8):
        for b in bases:
            seeds.append(b + rng.normal(0.0, sig, 7))
    for _ in range(n_random):
        seeds.append(rng.uniform(lo, hi))
    out = []

    def try_seed(q0):
        q, ok, _ep, _er = _ik_solve(model, data, target_pos, R_des, q_start=q0, iters=200)
        if not ok:
            return
        if float(np.min(np.minimum(q - lo, hi - q))) < IK_LIMIT_MARGIN:
            return
        if any(float(np.linalg.norm(q - x)) < 0.25 for x in out):
            return
        out.append(q)

    for q0 in seeds:
        try_seed(q0)
    extra = 0
    while len(out) < keep and extra < max_random:
        extra += 1
        try_seed(rng.uniform(lo, hi))
    q_cur = np.asarray(q_cur, float).reshape(7)
    out.sort(key=lambda q: float(np.linalg.norm(q - q_cur)))
    return out[:keep]


def _joint_path_min_z(model, data, q_from, q_to, n=24):
    """两个关节角之间做关节插值时，捏合点最低会到多少米。"""
    q_from = np.asarray(q_from, float).reshape(7)
    q_to = np.asarray(q_to, float).reshape(7)
    zs = []
    for i in range(1, n):
        s = 0.5 - 0.5 * math.cos(math.pi * i / n)
        p, _ = _hand_pose(model, data, q_from + s * (q_to - q_from))
        zs.append(float(p[2]))
    if not zs:
        zs = [float(_hand_pose(model, data, q_to)[0][2])]
    return min(zs)


def _rot_angle_deg(Ra, Rb):
    """两个旋转矩阵之间的夹角（度）。"""
    Re = np.asarray(Ra, float).reshape(3, 3) @ np.asarray(Rb, float).reshape(3, 3).T
    c = max(-1.0, min(1.0, 0.5 * (float(np.trace(Re)) - 1.0)))
    return math.degrees(math.acos(c))


def _joint_path_orient_dev(model, data, q_from, q_to, R_from, R_des, n=24):
    """沿关节线性插值路径采样，手掌姿态最多偏离「R_from → R_des 的姿态插值」多少度。
    为什么要看这个：两个关节角之间直接线性插值，7 个关节一起动，中途手掌可能歪着走、
    原地转一大圈甚至翻过来 —— 手里夹着方块时这会把方块拧脱/甩掉（只检查捏合点高度不够）。"""
    q_from = np.asarray(q_from, float).reshape(7)
    q_to = np.asarray(q_to, float).reshape(7)
    R_from = np.asarray(R_from, float).reshape(3, 3)
    R_des = np.asarray(R_des, float).reshape(3, 3)
    dev_max = 0.0
    for i in range(n + 1):
        s = i / float(n)
        _, R = _hand_pose(model, data, q_from + s * (q_to - q_from))
        dev_max = max(dev_max, _rot_angle_deg(R, grasp_pose.slerp_rotation(R_from, R_des, s)))
    return dev_max


def _joint_path_peak_rates(model, data, q_from, q_to, n=24):
    """沿关节线性插值路径采样，返回 (每单位进度 s 的最大捏合点位移 m, 每单位 s 的最大手掌转角 rad)。
    实际执行时 s 走余弦曲线，峰值 ṡ = π/(2T)，乘上这两个数就是峰值线速度/角速度。"""
    q_from = np.asarray(q_from, float).reshape(7)
    q_to = np.asarray(q_to, float).reshape(7)
    ds = 1.0 / float(n)
    v_max = 0.0
    w_max = 0.0
    p_prev = R_prev = None
    for i in range(n + 1):
        s = i / float(n)
        p, R = _hand_pose(model, data, q_from + s * (q_to - q_from))
        if p_prev is not None:
            v_max = max(v_max, float(np.linalg.norm(np.asarray(p) - p_prev)) / ds)
            w_max = max(w_max, math.radians(_rot_angle_deg(R, R_prev)) / ds)
        p_prev = np.asarray(p, float).copy()
        R_prev = np.asarray(R, float).copy()
    return v_max, w_max


def _track_ok(model, data, q_start, target_pos, R_goal, n=50, max_step=TRACK_MAX_STEP):
    """试跑一段「直线 + 姿态插值 + 逐帧局部 IK」的移动：从 q_start 出发能不能连续跟下来。
    用来验证规划出来的解后面接着的垂直下降/放置不会卡住或跳变。"""
    q = np.asarray(q_start, float).reshape(7).copy()
    p0, R0 = _hand_pose(model, data, q)
    target_pos = np.asarray(target_pos, float).reshape(3)
    R_goal = np.asarray(R_goal, float).reshape(3, 3)
    for i in range(1, n + 1):
        s = 0.5 - 0.5 * math.cos(math.pi * i / n)
        q2, ok, _ep, _er = _ik_solve(model, data, p0 + s * (target_pos - p0),
                                     grasp_pose.slerp_rotation(R0, R_goal, s), q_start=q)
        if not ok or float(np.max(np.abs(q2 - q))) > max_step:
            return False
        q = q2
    return True


def plan_joint_move(model, data, q_cur, target_pos, R_des, follow_pos=None, follow_R=None):
    """规划一次大范围移动，返回目标关节角 q_goal（找不到合适解返回 None）。

    target_pos/R_des：这次移动要到的位姿（捏合点 + 手掌姿态）
    follow_pos/follow_R：紧接着要做的直线移动（垂直下降 / 下降放置）；给了就要求
                         从候选解出发能连续跟踪过去。
    候选解要过三关：①紧跟着的直线能试跑跟踪 ②关节插值途中手掌不甩腕/不翻腕（偏离姿态
    插值 ≤ ORIENT_MAX_DEV）③途中捏合点不贴桌面（≥ GRASP_CLEAR_Z）。
    依次优先：三关全过 > 只过跟随试跑 > 只过姿态 > 只过高度 > 都不满足；
    同类里先选偏离/高度罚分小的、再选离当前关节角最近的。
    常规预位下不去（跟随试跑失败）而目标又高于 LOW_APPROACH_Z 时，自动改用低空预位再规划一次。
    """
    target_pos = np.asarray(target_pos, float).reshape(3)
    R_des = np.asarray(R_des, float).reshape(3, 3)
    follow_R = R_des if follow_R is None else np.asarray(follow_R, float).reshape(3, 3)
    q_cur = np.asarray(q_cur, float).reshape(7)
    R_from = _hand_pose(model, data, q_cur)[1]        # 起点手掌姿态（当前姿态）

    def once(tp):
        best = None
        for q in _ik_candidates(model, data, tp, R_des, q_cur):
            zmin = _joint_path_min_z(model, data, q_cur, q)
            z_ok = zmin >= GRASP_CLEAR_Z
            dev = _joint_path_orient_dev(model, data, q_cur, q, R_from, R_des)
            o_ok = dev <= ORIENT_MAX_DEV
            f_ok = True if follow_pos is None else _track_ok(model, data, q, follow_pos, follow_R)
            d = float(np.linalg.norm(q - q_cur))
            if z_ok and o_ok and f_ok:
                return ((0.0, 0.0, 0.0, 0.0, d), q)   # 按距离排序的，第一个三关全过的就是最近的好解
            # 都同类别时：越贴近高度下限 / 姿态偏得越离谱越差，其次才看关节距离
            score = (0.0 if f_ok else 1.0,
                     0.0 if o_ok else 1.0,
                     0.0 if z_ok else 1.0,
                     max(0.0, GRASP_CLEAR_Z - zmin)
                     + max(0.0, dev - ORIENT_MAX_DEV) / 180.0 * 0.05,
                     d)
            if best is None or score < best[0]:
                best = (score, q)
        return best

    best = once(target_pos)
    # 一些靠近底座的落点（水平距离 < ~0.25m）在常规高空预位 z≈0.22 处几乎折叠到肘部限位，
    # 从那里垂直下降到放下的高度会穿过关节限位造成的「走不通区」（试跑必失败）。
    # 这种情况改把预位放低到 LOW_APPROACH_Z：低处的 IK 解友好、垂直下降能连续跟下来，
    # 且 0.12m 时手中方块底面仍比桌面方块顶面（0.044）高约 5cm。
    # 只跟着下降目标（follow_pos）才需要这么试。
    if follow_pos is not None and target_pos[2] > LOW_APPROACH_Z + 0.01:
        all_ok = best is not None and best[0][0] == 0.0 and best[0][1] == 0.0 and best[0][2] == 0.0
        if not all_ok:
            low_pos = target_pos.copy()
            low_pos[2] = LOW_APPROACH_Z
            best_low = once(low_pos)
            if (best_low is not None and best_low[0][0] == 0.0
                    and best_low[0][1] == 0.0 and best_low[0][2] == 0.0):
                print("      [规划] 常规预位 z=%.2f 下不去，改用低空预位 z=%.2f m"
                      % (target_pos[2], LOW_APPROACH_Z))
                return best_low[1]
    return None if best is None else best[1]


def _limit_joint_step(q_new, q_prev, max_step=MOVE_MAX_STEP):
    """限制一帧内关节指令的变化量，防止逐帧 IK 在奇异位/限位附近突然跳到另一支解
    （单帧几弧度的指令会让机械臂猛甩、手里方块被甩脱）。返回 (q_out, 是否触发限幅)。"""
    q_new = np.asarray(q_new, float).reshape(7)
    q_prev = np.asarray(q_prev, float).reshape(7)
    dq = q_new - q_prev
    if float(np.max(np.abs(dq))) <= max_step:
        return q_new, False
    return q_prev + np.clip(dq, -max_step, max_step), True


def reset_pose(model, data):
    """回到初始姿态：手臂 HOME，夹爪张开"""
    data.qpos[:7] = HOME
    data.qpos[7:9] = [0.04, 0.04]
    data.ctrl[:7] = HOME
    data.ctrl[7] = 255
    mujoco.mj_forward(model, data)


# ---------- 动作序列 ----------
# 每个阶段：(名字, 时长(秒), 动作类型, 动作参数)
#   move : 捏合中心从阶段起点平滑移到参数给的绝对坐标（逐帧 IK 跟踪笛卡尔直线）
#          参数可以是 (x,y,z)（姿态沿用默认垂直向下），
#          或 ((x,y,z), R_des)（同时规定末端姿态，6-DoF）。
#   jmove: 大范围移动 —— 先规划目标关节角（多解挑选 + 试跑下一段直线），
#          再在关节空间从当前关节角平滑插值过去（不逐帧 IK，不会跳变）
#          参数同 move；阶段开始时会看紧随其后的 move 阶段作为「跟随试跑」的目标。
#   grip : 夹爪控制量从阶段起点平滑变到参数值（255=张开，0=合拢）
#   hold : 保持不动
# grasps：可选，{颜色: (pos, R_des)} 的抓取位姿表（来自 3D 检测 + grasp_pose）。
#          没给某颜色时回退到 CUBES 里写死的 x/y、默认垂直向下（旧行为）。
def make_phases(tasks, grasps=None):
    grasps = grasps or {}
    phases = [("准备", 0.8, "hold", None)]
    retry_to = {}
    for color, drop in tasks:
        # 抓取目标的中心、姿态：优先用 3D 检测给出的 6-DoF 位姿，否则回退写死坐标
        g = grasps.get(color)
        if g is not None:
            center, R_pick = np.asarray(g[0], float), np.asarray(g[1], float).reshape(3, 3)
        else:
            center, R_pick = CUBES[color].copy(), R_DES
        # 抓取点 = 物体中心再抬高 GRASP_DZ（2mm）：指尖垫夹在方块高度正中，
        # 上下对称受力、接触面积最大，不会像只夹上半边那样产生下坠/翻转力矩。
        # 预抓/抬起保持同一姿态，只沿世界 +z 抬高。
        pick_pt = center + np.array([0.0, 0.0, GRASP_DZ])
        # 先升到「高空安全高度」再转姿态 + 水平移动，最后垂直下降到抓取点：
        # 姿态旋转（yaw 对齐）只发生在高空，避免在低空/邻块旁边甩手腕扫到别的方块。
        pre = center + np.array([0.0, 0.0, SAFE_H])
        start = len(phases)
        phases += [
            ("伸向 %s 上方（高空转向）" % color, 1.8, "jmove", (pre, R_pick)),
            ("垂直下降", 1.4, "move", (pick_pt, R_pick)),
            ("合爪", 0.7, "grip", 0.0),
            ("夹稳", 0.5, "hold", None),
            ("检查是否夹住", 0.05, "check", 0.008),
            ("抬起", 1.4, "move", (center + np.array([0.0, 0.0, SAFE_H]), R_pick)),
            ("平移搬运", 1.8, "jmove", (drop + np.array([0.0, 0.0, SAFE_H]), R_DES)),
            # 落点 drop 表示「方块中心应到的位置」；松爪时捏合中心 = drop + GRASP_DZ
            # （方块中心比捏合中心低 GRASP_DZ）。旧版这里没加 GRASP_DZ，捏合中心直接
            # 降到 0.022 会把手里方块往桌面里压 8mm，被桌面顶回去时容易滑脱。
            ("下降放置", 1.0, "move", (drop + np.array([0.0, 0.0, GRASP_DZ]), R_DES)),
            ("松爪", 0.7, "grip", 255.0),
            ("等方块站稳", 0.4, "hold", None),
            ("把手抬开", 1.0, "move", (drop + np.array([0.0, 0.0, SAFE_H]), R_DES)),
        ]
        for k in range(len(phases) - start):
            retry_to[start + k] = start     # 本任务每一句，抓空都跳回本任务开头
    phases.append(("结束（拖动鼠标看看）", 99999.0, "hold", None))
    return phases, retry_to


def _split_move_arg(arg):
    """把 move 阶段的参数拆成 (target_pos, R_des)。
    兼容旧写法：arg 是纯 (x,y,z) 时姿态用默认 R_DES。"""
    if isinstance(arg, tuple) and len(arg) == 2 and np.asarray(arg[1]).size == 9:
        return np.asarray(arg[0], float), np.asarray(arg[1], float).reshape(3, 3)
    return np.asarray(arg, float), R_DES

PHASES, RETRY_TO = make_phases(TASKS)



class _NullViewer:
    """无窗口模式用的"假窗口"：接口和真 viewer 一样（is_running/sync/set_texts/cam），
    但什么都不画，也就不碰 GLFW/WSLg。"""

    def __init__(self):
        import types
        self.cam = types.SimpleNamespace(lookat=np.array([0.20, 0.0, 0.33]),
                                         distance=1.95, azimuth=150, elevation=-17)
        self.closed = False

    def is_running(self):
        return not self.closed

    def sync(self):
        pass

    def set_texts(self, *args, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _make_watch(model, data):
    """按环境变量 SIM_WATCH 开启擦碰监测（默认关，不改变原有行为）。
    SIM_WATCH=1 开启；SIM_WATCH_MM 可改位移阈值（默认 3mm）。"""
    flag = os.environ.get("SIM_WATCH", "").strip().lower()
    if flag in ("", "0", "false", "off", "no"):
        return None
    try:
        from collision_watch import CollisionWatch
        mm = float(os.environ.get("SIM_WATCH_MM", "3.0"))
        watch = CollisionWatch(model, data, push_mm=mm)
        if not watch.cube_body:
            print("[擦碰监测] 初始化失败：没找到 cube_* body，监测未生效")
            return None
        print("[擦碰监测] 已开启：非目标方块单帧位移 > %.1f mm 或与夹爪/手臂接触会报警" % mm)
        return watch
    except Exception as exc:
        print("[擦碰监测] 初始化失败：%s" % exc)
        return None


def run_loop(model, data, viewer, stop_at_end=False):
    """主循环：每个窗口帧推进 10 个物理步(20ms)，并把状态同步给窗口。

    stop_at_end=True：跑完最后阶段("结束")停 0.6s 就返回，交给外层做下一句指令；
    stop_at_end=False（默认，老行为）：无窗口 1s 后自动收工、有窗口一直留着直到用户关。
    返回 True 表示本句因连续抓空被提前中止（目标没搬成）。
    """
    dt = model.opt.timestep
    n_steps = 10                    # 每帧 10 * 2ms = 20ms 仿真
    frame_target = n_steps * dt     # 20ms 真实时间 -> 约 50 帧/秒

    phase_i = 0
    retries = 0                     # 已经重试了几次

    t_start = data.time
    p0 = pinch(model, data).copy()
    g0 = float(data.ctrl[7])
    R0 = data.xmat[model.body("hand").id].reshape(3, 3).copy()   # 本阶段起点的夹爪姿态
    jm_q0 = None                    # jmove 阶段：起点关节角 / 规划出来的目标关节角 / 实际用时
    jm_goal = None
    jm_dur = None
    clamp_warned = False            # 本阶段是否已经提示过「逐帧 IK 跳变被限幅」
    entering = True
    failed = False                                               # 连续抓空提前中止
    watch = _make_watch(model, data)                             # 可选：擦碰监测
    cur_color = None                # 当前任务要抓的方块颜色（从「伸向 X 上方」阶段名里取）
    drop_warned = False             # 本任务是否已经提示过「方块从夹爪滑落」
    slip_warned = False             # 本任务是否已经提示过「方块开始相对夹爪滑移」

    while viewer.is_running():
        frame_begin = time.perf_counter()

        # 用户在窗口里点了 Reset：data.time 被清零，我们也从头再来
        if data.time < t_start - 1e-9:
            reset_pose(model, data)
            phase_i = 0
            retries = 0
            t_start = data.time
            p0 = pinch(model, data).copy()
            g0 = float(data.ctrl[7])
            entering = True
            jm_q0 = jm_goal = jm_dur = None
            clamp_warned = False
            cur_color, drop_warned, slip_warned = None, False, False
            set_status(state="running", stage=PHASES[0][0], progress=0.0,
                       message="已点 Reset，从头重演")

        for _ in range(n_steps):
            name, dur, kind, arg = PHASES[phase_i]
            # jmove 阶段规划后可能按 JMOVE_MAX_SPEED 限速拉长时长
            dur_eff = jm_dur if (kind == "jmove" and jm_dur is not None) else dur

            # 本阶段做完了 -> 进入下一阶段，记下新起点
            if data.time - t_start >= dur_eff and phase_i < len(PHASES) - 1:
                phase_i += 1
                t_start = data.time
                p0 = pinch(model, data).copy()
                g0 = float(data.ctrl[7])
                entering = True
                jm_q0 = jm_goal = jm_dur = None
                clamp_warned = False
                report_phase(phase_i)          # 告诉网页：现在走到哪个阶段了
                continue

            if entering:
                # 记下本阶段起点的夹爪姿态：move 阶段把姿态从它平滑插值到目标 R_des，
                # 避免阶段切换瞬间姿态阶跃、手腕原地甩转扫到旁边的方块。
                R0 = data.xmat[model.body("hand").id].reshape(3, 3).copy()
                print("[%5.2fs] %s" % (data.time, name))
                entering = False
                clamp_warned = False

                # 从「伸向 <颜色> 上方（高空转向）」阶段名里记下本任务要搬哪块方块；
                # 进入下一块时重置掉落提示，后面「抬起 / 平移搬运 / 下降放置」会盯着它还在不在夹爪里。
                if name.startswith("伸向 ") and len(name.split()) > 1:
                    cur_color = name.split()[1]
                    drop_warned, slip_warned = False, False
                elif name.startswith("准备") or name.startswith("结束"):
                    cur_color, drop_warned, slip_warned = None, False, False

                # 检查阶段：进入时读一次手指实际开口，判断夹没夹到东西
                if kind == "check":
                    opening = float(data.qpos[7])      # 手指张开量（米）
                    if opening > float(arg):
                        print("      → 夹住了（手指开口 %.1f mm）" % (opening * 1000))
                    elif retries < MAX_RETRY:
                        retries += 1
                        print("      → 抓空了（手指闭到 %.1f mm），张开重试 %d/%d"
                              % (opening * 1000, retries, MAX_RETRY))
                        data.ctrl[7] = 255.0           # 先把夹爪张开
                        phase_i = RETRY_TO.get(phase_i, 0)   # 回到本任务开头，重演这一段
                        t_start = data.time
                        p0 = pinch(model, data).copy()
                        g0 = float(data.ctrl[7])
                        entering = True
                        jm_q0 = jm_goal = jm_dur = None
                        report_phase(phase_i)
                        set_status(message="抓空了，正在重试 %d/%d" % (retries, MAX_RETRY))
                        continue
                    else:
                        print("      → 连续抓空 %d 次，放弃重试，停在原地" % MAX_RETRY)
                        failed = True
                        phase_i = len(PHASES) - 1      # 跳到最后一个"hold"阶段不动
                        t_start = data.time
                        p0 = pinch(model, data).copy()
                        g0 = float(data.ctrl[7])
                        entering = True
                        jm_q0 = jm_goal = jm_dur = None
                        set_status(state="stopped", stage="已停止",
                                   progress=1.0,
                                   message="连续抓空 %d 次，已停下来" % MAX_RETRY)
                        continue

                # 大范围移动阶段：先规划目标关节角，再在关节空间平滑插值过去。
                # 下一阶段如果是直线移动（垂直下降 / 下降放置），规划时要求从候选解能试跑通过。
                if kind == "jmove":
                    target_pos, R_t = _split_move_arg(arg)
                    follow_pos, follow_R = None, None
                    if phase_i + 1 < len(PHASES) and PHASES[phase_i + 1][2] == "move":
                        follow_pos, follow_R = _split_move_arg(PHASES[phase_i + 1][3])
                    q_now = np.asarray(data.ctrl[:7], float).copy()
                    q_goal = plan_joint_move(model, data, q_now, target_pos, R_t,
                                             follow_pos=follow_pos, follow_R=follow_R)
                    jm_q0, jm_goal = q_now, q_goal
                    if q_goal is None:
                        jm_dur = None
                        print("      [规划] 没找到合适的关节解，这一段退回逐帧 IK")
                    else:
                        dq_max = float(np.max(np.abs(q_goal - q_now)))
                        R_from = _hand_pose(model, data, q_now)[1]
                        dev = _joint_path_orient_dev(model, data, q_now, q_goal, R_from, R_t)
                        v_ps, w_ps = _joint_path_peak_rates(model, data, q_now, q_goal)
                        # 余弦插值峰值速度 = 变化量 * π/(2*时长)；关节/线速度/角速度任一超限就把时长拉长
                        # （搬着方块走时，线速度和手腕角速度太快会把方块晃掉/拧掉）
                        need = max(dq_max * (0.5 * math.pi) / JMOVE_MAX_SPEED,
                                   v_ps * (0.5 * math.pi) / JMOVE_V_MAX,
                                   w_ps * (0.5 * math.pi) / JMOVE_W_MAX)
                        jm_dur = max(dur, need)
                        print("      [规划] 关节空间移动：最大关节变化 %.2f rad，用时 %.1f s，"
                              "路径最低捏合高度 %.2f m，姿态最大偏离 %.0f°"
                              % (dq_max, jm_dur,
                                 _joint_path_min_z(model, data, q_now, q_goal), dev))


            s = min(max((data.time - t_start) / dur_eff, 0.0), 1.0)
            s = 0.5 - 0.5 * np.cos(np.pi * s)       # 余弦曲线：起停都柔和

            if kind == "jmove":
                if jm_goal is not None:
                    # 关节空间平滑插值：起点/终点都是规划好的、能连续接上下一段直线的姿态
                    data.ctrl[:7] = jm_q0 + s * (jm_goal - jm_q0)
                else:
                    # 规划失败兜底：沿用原来的逐帧 IK 跟踪
                    target_pos, R_des = _split_move_arg(arg)
                    target = p0 + s * (target_pos - p0)
                    R_cur = grasp_pose.slerp_rotation(R0, R_des, s)
                    q_out, clamped = _limit_joint_step(solve_ik(model, data, target, R_des=R_cur),
                                                       data.ctrl[:7])
                    if clamped and not clamp_warned:
                        clamp_warned = True
                        print("      [保护] 逐帧 IK 解跳变超过 %.2f rad，已限幅（阶段：%s）"
                              % (MOVE_MAX_STEP, name))
                    data.ctrl[:7] = q_out
            elif kind == "move":
                target_pos, R_des = _split_move_arg(arg)
                target = p0 + s * (target_pos - p0)
                # 位置和姿态同步平滑过渡：s=0 是起点姿态 R0，s=1 是目标姿态 R_des
                R_cur = grasp_pose.slerp_rotation(R0, R_des, s)
                q_out, clamped = _limit_joint_step(solve_ik(model, data, target, R_des=R_cur),
                                                   data.ctrl[:7])
                if clamped and not clamp_warned:
                    clamp_warned = True
                    print("      [保护] 逐帧 IK 解跳变超过 %.2f rad，已限幅（阶段：%s）"
                          % (MOVE_MAX_STEP, name))
                data.ctrl[:7] = q_out
            elif kind == "grip":
                data.ctrl[7] = g0 + s * (float(arg) - g0)

            mujoco.mj_step(model, data)

            # 夹着方块搬运时，盯着被夹方块还在不在捏合点正下方：一旦滑落/被甩脱立刻报出
            # 掉在哪个阶段、方块掉到多高、偏了多远，方便定位是夹取、抬起还是搬运出的问题。
            if cur_color and not drop_warned and name in DROP_WATCH_PHASES:
                pp = pinch(model, data)
                dropped, cz, dz, dxy = _cube_drop_check(model, data, cur_color, pp)
                if not dropped and not slip_warned and name in SLIP_WATCH_PHASES and \
                        (dz > GRASP_DZ + SLIP_DZ_TOL or dxy > SLIP_XY_TOL):
                    # 只是刚开始滑（还没掉）：把此刻方块相对捏合点偏了多少、手掌歪了多少、指尖开口多少记下来
                    slip_warned = True
                    R_hand = data.xmat[model.body("hand").id].reshape(3, 3)
                    tilt = math.degrees(math.acos(max(-1.0, min(1.0, -float(R_hand[2, 2])))))
                    print("      [滑移] %s 方块在阶段「%s」相对夹爪滑了：(下移 %.1f mm, 侧偏 %.1f mm)，"
                          "手掌倾斜 %.0f°，指尖开口 %.1f mm"
                          % (cur_color, name, (dz - GRASP_DZ) * 1000.0, dxy * 1000.0,
                             tilt, float(data.qpos[7]) * 1000.0))
                if dropped:
                    drop_warned = True
                    print("      [掉落] %s 方块在阶段「%s」从夹爪滑落：方块 z=%.3f m，"
                          "捏合点 z=%.3f m，垂直差 %.0f mm，水平差 %.0f mm，指尖开口 %.1f mm"
                          % (cur_color, name, cz, pp[2], dz * 1000.0, dxy * 1000.0,
                             float(data.qpos[7]) * 1000.0))

        if watch is not None:
            watch.observe(PHASES[phase_i][0], phase_i, data)

        # 窗口左上角显示当前阶段
        try:
            viewer.set_texts((None, None, "阶段", PHASES[phase_i][0]))
        except Exception:
            pass
        viewer.sync()

        # 按真实时间控速：渲染慢的话会自动变慢动作，但动作不会跳
        rest = frame_target - (time.perf_counter() - frame_begin)
        if rest > 0:
            time.sleep(rest)

        if phase_i == len(PHASES) - 1:
            idle = data.time - t_start
            # 连续多句/会话模式：这一句做完稍停一下就交回外层，窗口不关
            if stop_at_end and idle >= 0.6:
                break
            # 无窗口模式没有"用户关窗口"这个动作：进到最后"结束"阶段停 1 秒就自己收工
            if isinstance(viewer, _NullViewer) and idle >= 1.0:
                viewer.closed = True

    if watch is not None:
        watch.report()
    return failed


def _poll_inbox(path):
    """收件箱文件里有下一句就取走并返回；没有返回 None。"""
    if not path or not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            text = f.read().strip()
    except Exception:
        return None
    try:
        os.remove(path)
    except Exception:
        pass
    return text or None


def wait_for_instruction(viewer, inbox_path=INBOX_PATH, poll=0.02):
    """会话模式：一句做完后等下一句 —— 在终端输入后回车，或把文字写进收件箱文件。
    等待期间窗口照常刷新（不会卡成"未响应"）。返回指令字符串；窗口关闭返回 None。"""
    print("等待下一句指令：在终端直接输入后回车，或把文字写进 %s；输入 quit 退出" % inbox_path)
    set_status(state="idle", stage="等待下一句指令", progress=1.0,
               message="上一句已完成；在终端输入下一句指令，或写入 outputs/next_instruction.txt")
    stdin_ok = True
    try:
        import select  # noqa: F401
    except Exception:
        stdin_ok = False
    while viewer.is_running():
        text = _poll_inbox(inbox_path)
        if text:
            return text
        if stdin_ok:
            try:
                import select
                ready, _, _ = select.select([sys.stdin], [], [], poll)
                if ready:
                    line = sys.stdin.readline()
                    if line == "":
                        stdin_ok = False      # 终端 EOF（Ctrl-D / 管道结束）：不再等键盘
                    else:
                        line = line.strip()
                        if line:
                            return line
            except Exception:
                stdin_ok = False
        else:
            time.sleep(poll)
        try:
            viewer.set_texts((None, None, "等待下一句指令",
                              "type in terminal, or write outputs/next_instruction.txt"))
            viewer.sync()
        except Exception:
            pass
    return None


def main():
    global PHASES, RETRY_TO, TASKS

    model = mujoco.MjModel.from_xml_path(MODEL_PATH)
    data = mujoco.MjData(model)

    # 夹爪伺服默认很软(约 2N)，放大到 20N 量级才夹得住方块
    model.actuator_gainprm[7, :3] = [0.01568627451 * K_GRIP, 0, 0]
    model.actuator_biasprm[7, :3] = [0, -100 * K_GRIP, -10 * K_GRIP]

    reset_pose(model, data)

    # 桌角区域（场景里 zone_red / zone_blue 两块色板）：给「放到蓝色区域」这类指令排落点用
    try:
        zones = look.zones_from_model(model)
    except Exception as exc:
        print("读取桌角区域失败（%s），按无区域继续" % exc)
        zones = {}
    if zones:
        print("桌角区域：%s" % brain.zones_text(zones))
        for zc, zz in sorted(zones.items()):
            _x0, _x1, _y0, _y1 = zz["bbox"]
            print("   %-5s 区域 x %.3f~%.3f, y %.3f~%.3f" % (zc, _x0, _x1, _y0, _y1))

    # ---------- 指令队列：多句连续做（；分隔 / 多个参数 / --session 逐句输入）----------
    raw_args = list(sys.argv[1:])
    session = ("--session" in raw_args) or (
        os.environ.get("SIM_SESSION", "").strip().lower() in ("1", "true", "yes", "on"))
    args = [a for a in raw_args if a != "--session"]
    queue = sim_memory.split_instructions(args) or [INSTRUCTION]
    if len(queue) > 1:
        print("指令队列（共 %d 句；每句做完都会重新拍照、认出方块新位置再做下一句）：" % len(queue))
        for qi, q in enumerate(queue, 1):
            print("  %d) %s" % (qi, q))
    else:
        print("指令：%s" % queue[0])

    # ---------- 会话记忆：读上次留下的记录（只作参考，位置每次重新拍照为准）----------
    mem = sim_memory.SessionMemory(MEMORY_PATH)
    if mem.history:
        print("已加载会话记忆：之前做过 %d 句，上一句「%s」%s"
              % (len(mem.history), mem.last_instruction,
                 "，搬过 %s" % mem.last_moved if mem.last_moved else ""))
    if session:
        print("会话模式：每句做完会等下一句——终端输入回车，或写入 %s；输入 quit 结束"
              % INBOX_PATH)
        try:
            if os.path.exists(INBOX_PATH):
                os.remove(INBOX_PATH)       # 清掉上次残留，别一启动就当成新指令
        except Exception:
            pass

    # 告诉网页：已经开始干活了
    set_status(state="running", stage="拍照/出任务表", progress=0.0,
               message="正在拍照、认方块、让大脑出任务表…")

    # ---------- 第一件事：先把窗口打开（网页点完按钮 1 秒内就能看到它）----------
    if HEADLESS:
        print("无窗口模式：不弹 MuJoCo 窗口，后台跑物理、进度照常写到网页")
        viewer = _NullViewer()
    else:
        try:
            import mujoco.viewer as _mv      # 只有真要开窗口时才加载 GLFW
            viewer = _mv.launch_passive(model, data)
        except Exception as exc:
            print("实时窗口打开失败:", exc)
            print("请用 bash pick_live.sh 运行（它会把 WSL 需要的环境变量配好）")
            set_status(state="failed", message="实时窗口打开失败：%s" % exc)
            return

    viewer.cam.lookat[:] = (0.20, 0.0, 0.33)
    viewer.cam.distance = 1.95
    viewer.cam.azimuth = 150
    viewer.cam.elevation = -17

    with viewer:
        try:
            viewer.set_texts((None, None, "状态", "正在拍照、认方块…"))
            viewer.sync()
        except Exception:
            pass

        idx = 0
        while viewer.is_running():
            # ---------- 取下一句指令 ----------
            if idx < len(queue):
                instruction = queue[idx]
                idx += 1
            elif session and not HEADLESS:
                instruction = wait_for_instruction(viewer, INBOX_PATH)
                if instruction is None:
                    break
            else:
                break
            if instruction.strip().lower() in ("quit", "exit", "q", "退出", "结束"):
                print("收到退出指令，结束会话")
                break
            # 后面还有活吗？有就让 run_loop 做完这句就返回，不一直挂着窗口
            more = (idx < len(queue)) or (session and not HEADLESS)

            print("\n===== 第 %d 句：%s =====" % (len(mem.history) + 1, instruction))
            resolved = mem.resolve(instruction)
            if resolved != instruction:
                print("记忆：上一句搬过 %s，把这句里的「它 / 刚才那块」理解为它 → %s"
                      % (mem.last_moved, resolved))
            instruction = resolved

            # ---------- 先看一眼：照片 → 认方块（每句都重新拍，不沿用上一句的位置）----------
            print("先拍一张俯视照片，再让大脑想想要怎么干…")
            found, photo, Xw, Yw = brain.look_only(model, data)

            # 3D 检测 + 6-DoF 抓取位姿：再拍一帧拿顶面点云，估 yaw、构造抓取姿态
            grasps = {}
            try:
                _found_v, _img_v, _frame = look.see(model, data)
                _det = look.detect_verbose(_frame["rgb"], _frame["depth"], _frame["cam"])
                for _c, _d in _det.items():
                    _pos, _R, _yaw, _rel = grasp_pose.from_detection(_d)
                    grasps[_c] = (_pos, _R)
                    print("   %-7s 抓取位姿 pos=(%.3f,%.3f,%.3f) yaw=%.1f°%s"
                          % (_c, _pos[0], _pos[1], _pos[2], math.degrees(_yaw),
                             "" if _rel else "（yaw 不可靠，退化）"))
            except Exception as exc:
                print("   6-DoF 抓取位姿计算失败（%s），回退默认垂直向下" % exc)
                grasps = {}

            if photo is not None:
                from PIL import Image
                photo_path = os.path.join(OUT_DIR, "look.png")
                Image.fromarray(photo).save(photo_path)
                print("照片已保存 %s（这就是机械臂看到的画面）" % photo_path)

            if found:
                for color in CUBES:
                    if color in found:
                        print("   %-7s 看到在 (%.3f, %.3f)"
                              % (color, found[color][0], found[color][1]))
                    else:
                        print("   %-7s 没看到，用原来写死的位置" % color)
                CUBES.update(found)          # 用照片里认出来的位置，替换写死的坐标
                mem.update_positions(found)  # 记忆里的位置也用本次照片刷新

            # ---------- 再想一想：问大模型（云端调用约几秒；窗口这段时间一直开着）----------
            try:
                viewer.set_texts((None, None, "状态", "大脑正在思考…"))
                viewer.sync()
            except Exception:
                pass
            set_status(state="running", stage="等大脑出任务表", progress=0.0,
                       message="窗口已打开，大脑正在思考（云端模型调用中）…")
            tasks, source = brain.think(instruction, found, photo, Xw, Yw,
                                        memory_text=mem.context(), zones=zones)

            if tasks:
                TASKS = tasks                # 用大脑给的新任务表，替换写死的
                print("本次任务表（来自 %s）：" % source)
            elif more:
                # 连续做多句时，某一句没出任务就跳过，绝不能拿旧任务表重复搬
                print("这一句没有可执行的任务（来源：%s），跳过" % (source or "无"))
                mem.record(instruction, source or "无任务", [],
                           note="没有可执行任务，已跳过")
                continue
            else:
                print("没拿到新任务，沿用写死的任务表：")
            for color, dst in TASKS:
                print("   搬 %-7s → 放到 (%.3f, %.3f)，捏合高度 z=%.3f%s"
                      % (color, dst[0], dst[1], dst[2],
                         "（叠放）" if dst[2] > 0.03 else ""))
            PHASES, RETRY_TO = make_phases(TASKS, grasps)   # 坐标、任务、位姿都定了，重新生成剧本

            # 把任务表写进状态文件，网页上就能看到"要搬哪几块、放到哪"
            set_status(state="running", stage="准备", progress=0.0, message="",
                       tasks=[[c, round(float(d[0]), 3), round(float(d[1]), 3)]
                              for c, d in TASKS])

            try:
                aborted = run_loop(model, data, viewer, stop_at_end=more)
            except KeyboardInterrupt:
                break
            mem.record(instruction, source or "默认任务表", TASKS, aborted=aborted,
                       note=("连续抓空，提前中止" if aborted else ""))
            print("记忆已更新：%s（历史共 %d 条）"
                  % ("上一句搬过 %s" % mem.last_moved if mem.last_moved else "这一句没搬成",
                     len(mem.history)))

    if HEADLESS:
        print("仿真结束（无窗口模式）")
        set_status(message="搬完了（网页触发，无窗口模式）")   # 保留 state=done，别覆盖成 closed
    else:
        print("窗口已关闭")
        set_status(state="closed", message="窗口已关闭")


if __name__ == "__main__":
    main()
