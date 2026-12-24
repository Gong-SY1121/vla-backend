# pick_live.py —— 实时窗口版：先拍一张俯视照片认出方块位置，再让"大脑"决定搬哪块、
#                 放到哪，最后按任务表逐个搬走。
#
# 用法（在 vla-backend 环境、sim 目录下）：
#     bash scripts/pick_live.sh                    <- 推荐，环境变量都配好了
#     bash scripts/pick_live.sh "把红色和蓝色方块搬到左边"   <- 也可以临时换一句指令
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
import time
import numpy as np
import look
import brain
import mujoco
# 注意：不在这里 import mujoco.viewer。
# 它一 import 就会加载 GLFW（弹窗用的库），无窗口模式下懒得碰它，避免 WSLg 图形栈再崩。

# 本文件所在目录（sim/）与项目根目录
SIM_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SIM_DIR)
OUT_DIR = os.path.join(PROJECT_ROOT, "outputs")      # 生成的图片统一放这里
os.makedirs(OUT_DIR, exist_ok=True)
MODEL_PATH = os.path.join(SIM_DIR, "assets", "franka_emika_panda", "my_scene.xml")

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
K_GRIP = 10.0                   # 夹爪刚度放大倍数（默认太软，约 2N，放大到 20N 量级）
HOME = np.array([0.0, -0.3, 0.0, -1.6, 0.0, 1.6, 0.785])   # 机械臂初始姿态

# 一句话指令：给"大脑"听的话。命令行里另外写一句（bash pick_live.sh "..."）可以临时覆盖。
INSTRUCTION = "把红色和蓝色的方块搬到桌子上空着的地方，一个放左边一个放右边"

# 六个方块的中心坐标（和 my_scene.xml 里各 cube 的 pos 一致）
CUBES = {
    "red":    np.array([0.40,  0.00, 0.022]),
    "blue":   np.array([0.37,  0.18, 0.022]),
    "green":  np.array([0.37, -0.18, 0.022]),
    "cyan":   np.array([0.37,  0.34, 0.022]),
    "purple": np.array([0.37, -0.34, 0.022]),
    "yellow": np.array([0.29,  0.00, 0.022]),
}

# ---------- 搬运任务表：想搬哪几块、各自放到哪 ----------
# 每项 = (颜色, 落点坐标)。落点都选桌上空位，彼此至少隔 12cm，别撞到别的方块。
# 启动时这个表会被大脑给的新任务表替换；大脑没给出任务时才沿用下面这张（备用）。
TASKS = [
    ("red",    np.array([0.25, 0.14, 0.022])),
    ("yellow", np.array([0.25, 0.26, 0.022])),
    ("blue",   np.array([0.25, 0.38, 0.022])),
]


# 期望的手掌姿态：指尖朝下(z -> -z)，两指沿 y 方向开合(y -> +y)
R_DES = np.array([[-1.0, 0.0, 0.0],
                  [0.0, 1.0, 0.0],
                  [0.0, 0.0, -1.0]])

MAX_RETRY = 2                  # 抓空时最多自动重试几次



# ---------- 工具函数 ----------
def pinch(model, data):
    """两指捏合中心在世界坐标系里的位置，指尖位置"""
    z_axis = data.xmat[model.body("hand").id].reshape(3, 3)[:, 2]
    return data.xpos[model.body("hand").id] + TIP * z_axis


def solve_ik(model, data, target, iters=300, lam=0.02):
    """数值 IK（位置+姿态 6 维阻尼最小二乘）
    只负责算出 7 个关节的目标角，算完把 data.qpos 还原，不改物理状态。
    """
    q_keep = data.qpos[:7].copy()#保存初始姿态
    target = np.asarray(target, float)

    jp = np.zeros((3, model.nv))#位置雅可比
    jr = np.zeros((3, model.nv))#姿态雅可比

    # 迭代求解
    for _ in range(iters):
        mujoco.mj_kinematics(model, data)#更新机械臂位置和姿态
        mujoco.mj_comPos(model, data)#更新机械臂中心位置
        p = pinch(model, data)#指尖位置
        ep = target - p#位置误差
        R = data.xmat[model.body("hand").id].reshape(3, 3)#手掌姿态

        Re = R_DES @ R.T#期望手掌姿态误差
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
        data.qpos[:7] = np.clip(data.qpos[:7] + 0.4 * dq,
                                model.jnt_range[:7, 0], model.jnt_range[:7, 1])
    q_sol = data.qpos[:7].copy()
    data.qpos[:7] = q_keep
    mujoco.mj_kinematics(model, data)
    return q_sol


def reset_pose(model, data):
    """回到初始姿态：手臂 HOME，夹爪张开"""
    data.qpos[:7] = HOME
    data.qpos[7:9] = [0.04, 0.04]
    data.ctrl[:7] = HOME
    data.ctrl[7] = 255
    mujoco.mj_forward(model, data)


# ---------- 动作序列 ----------
# 每个阶段：(名字, 时长(秒), 动作类型, 动作参数)
#   move : 捏合中心从阶段起点平滑移到参数给的绝对坐标
#   grip : 夹爪控制量从阶段起点平滑变到参数值（255=张开，0=合拢）
#   hold : 保持不动
def make_phases(tasks):
    phases = [("准备", 0.8, "hold", None)]
    retry_to = {}
    for color, drop in tasks:
        pick = CUBES[color]
        start = len(phases)
        phases += [
            ("伸向 %s 上方" % color, 1.8, "move", pick + np.array([0.0, 0.0, 0.14])),
            ("垂直下降", 1.0, "move", pick + np.array([0.0, 0.0, 0.008])),
            ("合爪", 0.7, "grip", 0.0),
            ("夹稳", 0.5, "hold", None),
            ("检查是否夹住", 0.05, "check", 0.008),
            ("抬起", 1.4, "move", pick + np.array([0.0, 0.0, 0.20])),
            ("平移搬运", 1.8, "move", drop + np.array([0.0, 0.0, 0.20])),
            ("下降放到桌面", 1.0, "move", drop + np.array([0.0, 0.0, 0.00])),
            ("松爪", 0.7, "grip", 255.0),
            ("等方块站稳", 0.4, "hold", None),
            ("把手抬开", 1.0, "move", drop + np.array([0.0, 0.0, 0.20])),
        ]
        for k in range(len(phases) - start):
            retry_to[start + k] = start     # 本任务每一句，抓空都跳回本任务开头
    phases.append(("结束（拖动鼠标看看）", 99999.0, "hold", None))
    return phases, retry_to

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


def run_loop(model, data, viewer):
    """主循环：每个窗口帧推进 10 个物理步(20ms)，并把状态同步给窗口"""
    dt = model.opt.timestep
    n_steps = 10                    # 每帧 10 * 2ms = 20ms 仿真
    frame_target = n_steps * dt     # 20ms 真实时间 -> 约 50 帧/秒

    phase_i = 0
    retries = 0                     # 已经重试了几次

    t_start = data.time
    p0 = pinch(model, data).copy()
    g0 = float(data.ctrl[7])
    entering = True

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
            set_status(state="running", stage=PHASES[0][0], progress=0.0,
                       message="已点 Reset，从头重演")

        for _ in range(n_steps):
            name, dur, kind, arg = PHASES[phase_i]

            # 本阶段做完了 -> 进入下一阶段，记下新起点
            if data.time - t_start >= dur and phase_i < len(PHASES) - 1:
                phase_i += 1
                t_start = data.time
                p0 = pinch(model, data).copy()
                g0 = float(data.ctrl[7])
                entering = True
                report_phase(phase_i)          # 告诉网页：现在走到哪个阶段了
                continue

            if entering:
                print("[%5.2fs] %s" % (data.time, name))
                entering = False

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
                        report_phase(phase_i)
                        set_status(message="抓空了，正在重试 %d/%d" % (retries, MAX_RETRY))
                        continue
                    else:
                        print("      → 连续抓空 %d 次，放弃重试，停在原地" % MAX_RETRY)
                        phase_i = len(PHASES) - 1      # 跳到最后一个"hold"阶段不动
                        t_start = data.time
                        p0 = pinch(model, data).copy()
                        g0 = float(data.ctrl[7])
                        entering = True
                        set_status(state="stopped", stage="已停止",
                                   progress=1.0,
                                   message="连续抓空 %d 次，已停下来" % MAX_RETRY)
                        continue


            s = min(max((data.time - t_start) / dur, 0.0), 1.0)
            s = 0.5 - 0.5 * np.cos(np.pi * s)       # 余弦曲线：起停都柔和

            if kind == "move":
                target = p0 + s * (np.asarray(arg, float) - p0)
                data.ctrl[:7] = solve_ik(model, data, target)
            elif kind == "grip":
                data.ctrl[7] = g0 + s * (float(arg) - g0)

            mujoco.mj_step(model, data)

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

        # 无窗口模式没有"用户关窗口"这个动作：进到最后"结束"阶段停 1 秒就自己收工
        if isinstance(viewer, _NullViewer) and phase_i == len(PHASES) - 1 \
                and data.time - t_start >= 1.0:
            viewer.closed = True


def main():

    global PHASES, RETRY_TO, TASKS

    model = mujoco.MjModel.from_xml_path(MODEL_PATH)
    data = mujoco.MjData(model)

    # 夹爪伺服默认很软(约 2N)，放大到 20N 量级才夹得住方块
    model.actuator_gainprm[7, :3] = [0.01568627451 * K_GRIP, 0, 0]
    model.actuator_biasprm[7, :3] = [0, -100 * K_GRIP, -10 * K_GRIP]

    reset_pose(model, data)

    # 告诉网页：已经开始干活了
    set_status(state="running", stage="拍照/出任务表", progress=0.0,
               message="正在拍照、认方块、让大脑出任务表…")

    # 指令：命令行里面另外给了一句就听命令行的，否则用上面写死的那句
    instruction = " ".join(sys.argv[1:]).strip() or INSTRUCTION
    print("指令：%s" % instruction)

    # ---------- 第一件事：先把窗口打开（网页点完按钮 1 秒内就能看到它）----------
    # 拍照、问大模型都挪到这之后做：窗口开着等，用户不用干等一个没反应的界面。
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

        # ---------- 先看一眼：照片 → 认方块（2~3 秒，EGL 离屏拍，不弹第二个窗口）----------
        print("先拍一张俯视照片，再让大脑想想要怎么干…")
        found, photo, Xw, Yw = brain.look_only(model, data)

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

        # ---------- 再想一想：问大模型（CPU 上 20~40 秒；窗口这段时间一直开着）----------
        try:
            viewer.set_texts((None, None, "状态", "大脑正在思考（约 20~40 秒）…"))
            viewer.sync()
        except Exception:
            pass
        set_status(state="running", stage="等大脑出任务表", progress=0.0,
                   message="窗口已打开，大脑正在思考（CPU 推理约 20~40 秒）…")
        tasks, source = brain.think(instruction, found, photo, Xw, Yw)

        if tasks:
            TASKS = tasks                # 用大脑给的新任务表，替换写死的
            print("本次任务表（来自 %s）：" % source)
        else:
            print("没拿到新任务，沿用写死的任务表：")
        for color, dst in TASKS:
            print("   搬 %-7s → 放到 (%.3f, %.3f)" % (color, dst[0], dst[1]))
        PHASES, RETRY_TO = make_phases(TASKS)   # 坐标、任务都定了，重新生成剧本

        # 把任务表写进状态文件，网页上就能看到"要搬哪几块、放到哪"
        set_status(state="running", stage="准备", progress=0.0, message="",
                   tasks=[[c, round(float(d[0]), 3), round(float(d[1]), 3)]
                          for c, d in TASKS])

        try:
            run_loop(model, data, viewer)
        except KeyboardInterrupt:
            pass
    if HEADLESS:
        print("仿真结束（无窗口模式）")
        set_status(message="搬完了（网页触发，无窗口模式）")   # 保留 state=done，别覆盖成 closed
    else:
        print("窗口已关闭")
        set_status(state="closed", message="窗口已关闭")


if __name__ == "__main__":
    main()
