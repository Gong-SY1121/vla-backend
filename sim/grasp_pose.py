"""grasp_pose.py —— 从 3D 检测结果推「6-DoF 抓取位姿」（纯 numpy，可单独单测）

这是「3D 升维」落到「能抓」的关键一步：
  - 旧版（pick_live.py 里写死的剧本）只知道方块的 x/y，抓取全靠经验值：
      伸到 (x, y, z+0.14) 上方 → 垂直降到 z+0.008 → 手指垂直向下合。
    它隐含两个假设：① 方块一定躺在桌面上（高度固定 0.044 顶面）；
    ② 夹爪永远垂直向下，不随方块的朝向（yaw）转。
  - 现在 look.detect_verbose 已经能给出每个方块顶面的 3D 点云，这里再算两件事：
      ① 顶面中心（已有）+ 顶面高度（已有）；
      ② yaw —— 方块顶面在水平面里的「主朝向角」，由顶面点云的协方差主方向估出来。

输出的是一个完整的目标位姿 (pos, R_des)：
  - pos   夹爪捏合中心在世界系里的位置（抓取时手指尖实际所在点）
  - R_des 夹爪 palm 的期望姿态（世界系旋转矩阵），满足 pick_live.pinch 的约定：
      第 1 列（x）朝「指尖方向」，本例指尖朝下 = (0,0,-1)；
      第 2 列（y）朝「两指开合方向」，本例沿方块 yaw 方向；
      第 3 列（z）= x × y，是 hand 本体系 +z（pick_live.pinch 用它的第 3 列当指尖方向）。
  所以 R_des 的构造是：x 列 = 指尖方向（世界系 -z），y 列 = 开合方向（yaw），
  z 列 = 它们的叉积，就能和 pick_live.solve_ik 里 6 维「位置+姿态」误差对齐。

注意：本模块几何部分不 import mujoco，yaw / 位姿构造都能在 Windows 上直接单测。
"""
import math

import numpy as np

# 夹爪本体系约定（务必和 pick_live.py 里 pinch / solve_ik 的用法一致）：
#   - 指尖方向 = palm 本体系的 +z（pick_live.pinch 用 xmat[hand][:,2] 当指尖方向）。
#   - R_des 的列分别是 palm 本体系的 x / y / z 轴在世界系的分量。
# 抓方块时我们希望：
#   - 指尖垂直朝下抓（指尖方向 = 世界 -z）;
#   - 两指沿方块的 yaw 方向张开（开合方向 = 世界系里 yaw 角对应的水平单位向量）。
# 于是：
#   R_des[:, 2] = (0, 0, -1)          # palm +z = 指尖方向 = 朝下
#   R_des[:, 0] = 开合方向（yaw）      # palm +x = 两指开合方向
#   R_des[:, 1] = R_des[:, 2] × R_des[:, 0]   # palm +y，保证右手正交
TIP_DIR_DOWN = np.array([0.0, 0.0, -1.0])   # 垂直向下抓取

# 预抓 / 放置的竖直偏移（米）。抓取「顶上先抬这么高再下降」、放置「先抬这么高再放下」。
APPROACH_H = 0.14
PLACE_H = 0.20


# ---------- yaw 估计 ----------
def yaw_from_points(xy, step_deg=0.5, min_points=10):
    """从顶面点云的 (x, y)（世界系，水平面）估方块「一条边的朝向角」yaw（弧度）。

    做法：**最小外接矩形**。在 [0°, 90°) 里按 step_deg 扫方向角 θ，把点云转到以 θ
    为轴的坐标系里，算轴对齐外接矩形的面积；面积最小时的 θ 就是方块一条边的方向。
    正方形旋转 θ 后，沿 θ 的矩形面积 = a²（最小），沿 θ+45° 是 2a²，所以能稳定
    恢复 yaw（模 90°：yaw 与 yaw±90° 等价，夹爪两指本就能反过来）。

    为什么不用 PCA：均匀正方形顶面的协方差矩阵是各向同性（两个特征值相等），
    主方向完全由噪声决定 —— 实测 yaw=0/15/30/45° 的均匀方形点云 PCA 全估错。

    入参 xy：形状 (N, 2) 的顶面点云 x/y 坐标。N 太小（<min_points）退回 yaw=0、
    reliable=False。
    返回 (yaw, reliable)：yaw 归一化到 (-45°, 45°]；reliable 看面积比：
    正方形 ≈ 0.5（最小面积 a² / 最大面积 2a²，< 0.85 判可靠），圆形 ≈ 1（不可靠）。
    """
    xy = np.asarray(xy, dtype=float)
    if xy.ndim != 2 or xy.shape[1] != 2 or xy.shape[0] < min_points:
        return 0.0, False
    xy = xy - xy.mean(axis=0)                 # 去中心，数值更稳
    degs = np.arange(0.0, 90.0, step_deg)
    areas = np.empty(degs.size)
    for i, d in enumerate(degs):
        t = math.radians(float(d))
        c, s = math.cos(t), math.sin(t)
        u = c * xy[:, 0] + s * xy[:, 1]
        v = -s * xy[:, 0] + c * xy[:, 1]
        areas[i] = (u.max() - u.min()) * (v.max() - v.min())
    i_min = int(np.argmin(areas))
    best_deg = float(degs[i_min])
    reliable = bool(areas[i_min] / max(float(areas.max()), 1e-18) < 0.85)
    yaw = math.radians(best_deg)
    yaw = (yaw + math.pi / 4) % (math.pi / 2) - math.pi / 4   # 归一化到 (-45°, 45°]
    return float(yaw), reliable


# ---------- 抓取位姿 ----------
def grasp_orientation(yaw):
    """由 yaw 构造夹爪 palm 的期望姿态 R_des（世界系 3x3，正交）。

    约定（见模块 docstring）：
      R_des[:, 2] = 指尖方向 = 垂直朝下 (0,0,-1)；
      R_des[:, 0] = 两指开合方向 = yaw 角对应的水平单位向量 (cos yaw, sin yaw, 0)；
      R_des[:, 1] = 第 3 列 × 第 0 列（右手系）。
    手指开合沿 yaw 方向 → 夹爪能「包住」方块与边对齐；对正方形，yaw 与 yaw±90° 等价。
    """
    c, s = math.cos(yaw), math.sin(yaw)
    grip_dir = np.array([c, s, 0.0])          # 开合方向（水平）
    zaxis = TIP_DIR_DOWN                        # 指尖方向（向下）
    yaxis = np.cross(zaxis, grip_dir)         # 正交补
    R = np.stack([grip_dir, yaxis, zaxis], axis=1)   # 列 = palm x/y/z
    return R


def grasp_pose(center, yaw, dz_lift=0.0):
    """由物体中心 + yaw 得到抓取位姿目标 (pos, R_des)。

    center  物体中心 (x, y, z)（世界系，来自 look.detect 的 3D 中心）
    yaw     由顶面点云估出的主朝向角（弧度）
    dz_lift 沿世界 +z 额外抬高的量（米），0 表示手指刚好在物体中心高度。
            pick_live 抓取时手指会在「中心高度」处合拢，理论上应略微偏下抓牢，
            这里保持与旧逻辑一致：物体中心即抓取高度。

    返回 (pos, R_des)：pos 3 向量，R_des 3x3 正交。
    """
    pos = np.asarray(center, dtype=float).reshape(3) + np.array([0.0, 0.0, dz_lift])
    return pos, grasp_orientation(yaw)


def approach(center, yaw, dz=APPROACH_H):
    """预抓位姿：在抓取位姿正上方 dz 米。用来先移到物体上方再垂直下降，避免横着撞到别的方块。

    返回 (pos, R_des)。
    """
    pos = np.asarray(center, dtype=float).reshape(3) + np.array([0.0, 0.0, dz])
    return pos, grasp_orientation(yaw)


# ---------- 从 detect_verbose 结果直接出位姿 ----------
def from_detection(d, dz_lift=0.0):
    """从 look.detect_verbose 的某一颜色结果 d 里取位姿。
    d 需含 "center"（x,y,z）与 "pts"（顶面点云）。返回 (pos, R_des, yaw, reliable)。
    点云 yaw 不可靠时 reliable=False（位姿仍给出，只是 yaw 近似）。"""
    center = np.asarray(d["center"], float)
    pts = np.asarray(d.get("pts", np.zeros((0, 3))), float)
    if pts.ndim == 2 and pts.shape[0] >= 3:
        yaw, reliable = yaw_from_points(pts[:, :2])
    else:
        yaw, reliable = 0.0, False
    pos, R = grasp_pose(center, yaw, dz_lift=dz_lift)
    return pos, R, yaw, reliable
