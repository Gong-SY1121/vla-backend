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
def yaw_from_points(xy):
    """从顶面点云的 (x, y)（世界系，水平面）估一个「主朝向角」yaw（弧度）。

    原理：把点云当作水平面里的二维点集，算它们的协方差矩阵 C，
    取最大特征值对应的特征向量 v（点云拉得最长的方向）作为方块一条边的方向。
    方块是正方形，这个方向模 90° 才有意义，所以把角归一化到 (-45°, 45°]，
    这样 0° 表示边与世界 x 轴对齐，45° 表示转了 45°，等价于 -45°。
    （正方形 90° 旋转对称：转 90° = 转 -90°，抓法没区别，夹爪两指本就可以反过来。）

    入参 xy：形状 (N, 2) 的顶面点云 x/y 坐标。N 太小（<3）时退化为 yaw=0 并把
    reliable 置 False。
    返回 (yaw, reliable)：yaw 弧度；reliable 表示是否有足够的点支撑这个估计。
    """
    xy = np.asarray(xy, dtype=float)
    if xy.ndim != 2 or xy.shape[1] != 2 or xy.shape[0] < 3:
        return 0.0, False
    xy = xy - xy.mean(axis=0)
    C = (xy.T @ xy) / xy.shape[0]           # 2x2 协方差（未除以自由度也一样）
    w, v = np.linalg.eigh(C)
    major = v[:, int(np.argmax(w))]         # 最大特征值对应的主方向
    yaw = math.atan2(major[1], major[0])
    # 归一化到 (-π/4, π/4]：正方形 90° 对称
    yaw = (yaw + math.pi / 4) % (math.pi / 2) - math.pi / 4
    # 可.靠性：主方向要真的比垂直方向「长」一截，否则点云接近圆/杂乱，yaw 没意义
    eig_ratio = float(w.max() / max(w.min(), 1e-12))
    reliable = bool(eig_ratio >= 1.5)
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
