"""view_live.py —— 在 MuJoCo 实时窗口里看「3D 定位」效果（鼠标拖动旋转）

和 eval/view_3d.py 的区别：那个把结果离屏画成 PNG/GIF；这个直接开一个真的
MuJoCo 窗口，由你自己拖动视角看——红方块悬空 60mm、蓝方块悬空 120mm，
每个方块顶上叠了三种标记：
    白圆盘  深度反投影检出的 3D 位置（new，本次 3D 升维）
    橙小球  旧方法（像素打到 z=0.044 平面、高度写死 0.022）以为的位置
    绿小点  真值（方块实际的中心）
白盘盖在方块顶面、绿点与它同心 → 定位准；橙球和绿点分开（或掉在桌面上）
→ 旧方法错，错多少看终端打印的 old |d| mm。

用法（WSL，项目根目录）：
    bash sim/scripts/view_live.sh                 # 推荐：自动配好渲染环境，默认场景 B
    bash sim/scripts/view_live.sh --scene A       # 全部在桌面
    bash sim/scripts/view_live.sh --scene C       # 抬高 + 倾斜相机检测
    bash sim/scripts/view_live.sh --lift red=0.10 # 自定义抬高（米），可写多个
    # 或者先 source sim/scripts/env.sh，再 python sim/view_live.py [同上参数]

窗口里：左键拖动旋转、右键平移、滚轮缩放；关窗口或 Ctrl+C 退出。
注意：
  - 这是静态展示（只显示那一帧的检测结果），不要点窗口上的 ▶ 运行，
    否则悬空的方块会掉到桌上，标记就和方块对不上了；
  - 只在 WSL 终端里手动运行——网页/后端触发弹窗会把 WSLg 带崩（见 pick_live.py）。
"""
import argparse
import os
import sys
import time

import numpy as np

SIM_DIR = os.path.dirname(os.path.abspath(__file__))
if SIM_DIR not in sys.path:
    sys.path.insert(0, SIM_DIR)

import egl_patch          # noqa: F401  必须在 import mujoco 之前（无显卡时用 Mesa 软件渲染）
import mujoco             # noqa: E402
import look               # noqa: E402
import pick_live as P     # noqa: E402

# ---------- 预置场景（与 eval/eval_3d.py 的三场景一致） ----------
TILT_CAM = dict(lookat=(0.30, 0.0, 0.0), distance=1.30, azimuth=90.0, elevation=-70.0)
SCENES = {
    "A": ("A 桌面·俯视", None, {}),
    "B": ("B 抬高·俯视（红+60mm 蓝+120mm）", None, {"red": 0.06, "blue": 0.12}),
    "C": ("C 抬高·倾斜检测（红+60mm 蓝+120mm）", TILT_CAM, {"red": 0.06, "blue": 0.12}),
}

# ---------- 标记的颜色（rgba）与大小（米） ----------
WHITE = (1.0, 1.0, 1.0, 1.0)      # 白圆盘：new，深度反投影检出
ORANGE = (1.0, 0.42, 0.0, 1.0)    # 橙小球：old，平面假设以为的位置
GREEN = (0.0, 1.0, 0.25, 1.0)     # 绿小点：真值
DISK_R = 0.018                    # 白盘半径（方块半边长 0.022，盘比方块顶面略小）
DISK_HH = 0.0006                  # 白盘半厚
OLD_R = 0.0065                    # 橙球半径
GT_R = 0.0040                     # 绿点半径

# 窗口左上角的英文说明（MuJoCo 界面字体没有中文字形，文字只用 ASCII）
TEXT_LEFT = "white disk = new 3D (depth unprojection) | orange = old (flat plane) | green = GT"
TEXT_RIGHT = "static view: drag to rotate, don't press Run"


# ---------- 场景：摆方块、拍图、检测 ----------
def parse_lift(items, base):
    """['red=0.06', ...] -> {'red': 0.06, ...}；items 为空就用场景自带的 base。"""
    if not items:
        return dict(base)
    lift = {}
    for it in items:
        k, sep, v = it.partition("=")
        k = k.strip().lower()
        if not sep or k not in look.HUES:
            raise SystemExit("--lift 写法应为 颜色=米，如 red=0.06；颜色可选：%s"
                             % ", ".join(look.HUES))
        lift[k] = float(v)
    return lift


def apply_lift(model, data, lift):
    """所有物体回初始状态，再把指定颜色的方块中心整体抬高 dz（只改 qpos，不跑物理）。"""
    data.qpos[:] = model.qpos0
    data.qvel[:] = 0.0
    for color, dz in lift.items():
        bid = model.body("cube_" + color).id
        adr = model.jnt_qposadr[model.body_jntadr[bid]]
        data.qpos[adr + 2] += dz
    mujoco.mj_forward(model, data)


def analyse(model, data, cam_cfg, lift):
    """摆好方块 → look 拍 RGB-D → 检出 3D 中心。顺带算旧方法（平面假设）的估计。

    返回 {"det": {颜色: detect_verbose 的结果}, "old": {颜色: (x,y,z)},
          "gt": {颜色: (x,y,z)}, "depth": 深度自检 info}
    """
    apply_lift(model, data, lift)

    q_keep = data.qpos[:7].copy()
    data.qpos[:7] = look.LOOK_POSE          # 手臂转到身后，别挡镜头
    mujoco.mj_forward(model, data)
    frame = look.shoot(model, data, cam_cfg)
    data.qpos[:7] = q_keep
    mujoco.mj_forward(model, data)

    det_all = look.detect_verbose(frame["rgb"], frame["depth"], frame["cam"])
    Xw_old, Yw_old = frame["cam"].plane_grid(look.CUBE_TOP_Z)   # 旧方法的像素→桌面映射

    out = {"det": {}, "old": {}, "gt": {}, "depth": frame["depth_info"]}
    for color in look.HUES:
        gt = np.array(data.xpos[model.body("cube_" + color).id], float)
        out["gt"][color] = gt
        d = det_all.get(color)
        if d is None:
            continue
        out["det"][color] = d
        rc = d["rc"]
        out["old"][color] = np.array([Xw_old[rc[:, 0], rc[:, 1]].mean(),
                                      Yw_old[rc[:, 0], rc[:, 1]].mean(), 0.022])
    return out


# ---------- 窗口里的标记（user_scn） ----------
def _geom(scn, gtype, size, pos, rgba):
    """往被动窗口的 user_scn 里加一个几何体。

    注意 size 的含义随类型变（MuJoCo mjv_initGeom 的约定）：
      球   (半径)                      → size = (r, r, r)
      圆柱 (半径, 半高)                → size = (r, half_height, 0)（第三个分量会被忽略）
    这就是为什么下面圆柱传的是 (DISK_R, DISK_HH, 0.0) 而不是 (r, r, half_h)。
    """
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, gtype, np.asarray(size, float),
                        np.asarray(pos, float), np.eye(3).ravel(),
                        np.asarray(rgba, float))
    scn.ngeom += 1


def add_markers(scn, info, show_old=True, show_gt=True):
    """白盘贴在检出顶面；橙球放在旧方法以为的顶面；绿点放在真值顶面。

    高度上错开 1~2mm，让三种标记叠在一起时也都能看到（绿点在最上、橙色次之）。
    """
    for color in look.HUES:
        d = info["det"].get(color)
        if d is None:
            continue
        c = np.asarray(d["center"], float)
        top = float(d["top_z"])
        # 白圆盘：躺在检出顶面上（圆柱轴向 = 世界 z，size=(半径, 半高)）
        _geom(scn, mujoco.mjtGeom.mjGEOM_CYLINDER,
              (DISK_R, DISK_HH, 0.0), (c[0], c[1], top + 0.0008), WHITE)
        # 橙球：旧方法以为的方块顶面中心（z 固定 0.022 中心 -> 0.044 顶面）
        if show_old and color in info["old"]:
            o = info["old"][color]
            _geom(scn, mujoco.mjtGeom.mjGEOM_SPHERE,
                  (OLD_R,) * 3, (o[0], o[1], look.CUBE_TOP_Z + 0.0024), ORANGE)
        # 绿点：真值（方块中心）投影到顶面
        if show_gt and color in info["gt"]:
            g = info["gt"][color]
            _geom(scn, mujoco.mjtGeom.mjGEOM_SPHERE,
                  (GT_R,) * 3, (g[0], g[1], g[2] + look.CUBE_HALF + 0.0034), GREEN)


# ---------- 终端汇总 ----------
def print_summary(info, title):
    di = info["depth"]
    print("\n【%s】深度自检: scale=%.4f  桌面残差 rms=%.2f mm  ok=%s"
          % (title, di["scale"], di["z_rms_mm"], di["ok"]))
    print("%-8s %-28s %-28s %-12s %s"
          % ("颜色", "检测 new (x,y,z)", "真值 (x,y,z)", "new |d| mm", "old |d| mm"))
    en, eo = [], []
    for color in look.HUES:
        gt = info["gt"].get(color)
        d = info["det"].get(color)
        if d is None or gt is None:
            print("%-8s 没认出" % color)
            continue
        c = np.asarray(d["center"], float)
        dn = float(np.linalg.norm(c - gt) * 1000)
        en.append(dn)
        o = info["old"].get(color)
        do = float(np.linalg.norm(o - gt) * 1000) if o is not None else float("nan")
        if o is not None:
            eo.append(do)
        print("%-8s (%6.3f, %6.3f, %6.3f)     (%6.3f, %6.3f, %6.3f)     %6.2f       %8.2f"
              % (color, c[0], c[1], c[2], gt[0], gt[1], gt[2], dn, do))
    if en:
        print("平均 3D 误差：new %.2f mm（最大 %.2f） / old %s mm（最大 %s）"
              % (np.mean(en), np.max(en),
                 ("%.2f" % np.mean(eo)) if eo else "-",
                 ("%.2f" % np.max(eo)) if eo else "-"))


# ---------- 实时窗口 ----------
def run_viewer(model, data, info, show_old=True, show_gt=True):
    import mujoco.viewer as mv
    try:
        viewer = mv.launch_passive(model, data)
    except Exception as exc:
        print("实时窗口打开失败:", exc)
        print("请在 WSL 终端里手动运行（有 WSLg 图形界面），推荐 bash sim/scripts/view_live.sh")
        return False

    # 默认视角：斜上方看整张桌子 + 悬空的方块
    viewer.cam.lookat[:] = (0.33, 0.0, 0.06)
    viewer.cam.distance = 1.70
    viewer.cam.azimuth = 135
    viewer.cam.elevation = -28

    with viewer:
        while viewer.is_running():
            # 每帧重画标记：被动窗口不会自己维护 user_scn，需要先清零再重加
            with viewer.lock():
                scn = viewer.user_scn
                if scn is not None:
                    scn.ngeom = 0
                    add_markers(scn, info, show_old=show_old, show_gt=show_gt)
            try:
                viewer.set_texts((None, None, TEXT_LEFT, TEXT_RIGHT))
            except Exception:
                pass
            viewer.sync()
            time.sleep(1.0 / 30.0)
    return True


def main():
    ap = argparse.ArgumentParser(description="在 MuJoCo 实时窗口里看 3D 定位效果（可拖动旋转）")
    ap.add_argument("--scene", choices=sorted(SCENES), default="B",
                    help="预置场景：A 桌面 / B 抬高 / C 抬高+斜视检测（默认 B）")
    ap.add_argument("--lift", nargs="+", metavar="COLOR=M",
                    help="自定义抬高（米），如 --lift red=0.06 blue=0.12；给了就覆盖场景自带")
    ap.add_argument("--no-old", action="store_true", help="不画旧方法（橙色小球）")
    ap.add_argument("--no-gt", action="store_true", help="不画真值（绿色小点）")
    args = ap.parse_args()

    title, cam_cfg, base_lift = SCENES[args.scene]
    lift = parse_lift(args.lift, base_lift)

    model = mujoco.MjModel.from_xml_path(P.MODEL_PATH)
    data = mujoco.MjData(model)

    info = analyse(model, data, cam_cfg, lift)
    P.reset_pose(model, data)                 # 手臂摆回 HOME（方块仍是抬高的）
    print_summary(info, title)
    print("窗口标记：白圆盘 = 深度反投影检出（new）；橙球 = 旧方法平面假设；绿点 = 真值")
    print("左键拖动旋转 / 右键平移 / 滚轮缩放；这是静态展示，别点 ▶ 运行（悬空方块会掉）")
    sys.stdout.flush()

    try:
        ok = run_viewer(model, data, info,
                        show_old=not args.no_old, show_gt=not args.no_gt)
    except KeyboardInterrupt:
        ok = True
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
