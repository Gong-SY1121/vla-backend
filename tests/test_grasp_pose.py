"""tests/test_grasp_pose.py —— 6-DoF 抓取位姿的纯 numpy 单测

不需要 MuJoCo、不需要 GPU、不联网，Windows / WSL 都能跑：
    python tests/test_grasp_pose.py
装了 pytest 之后也可以：
    pytest tests/test_grasp_pose.py -q
"""
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIM = os.path.join(ROOT, "sim")
if SIM not in sys.path:
    sys.path.insert(0, SIM)

import grasp_pose as gp   # noqa: E402


def _square_top(center, yaw, half=0.022, n=2000):
    """造一个和真实俯视相机看到的顶面点云一样的点集：
    44mm×44mm 正方形**均匀填充**（像素→面积均匀），再整体转 yaw、平移到 center。
    （之前用「一条直线」的假点云，PCA 能过，但真实均匀方形点云 PCA 会失效。）"""
    rng = np.random.default_rng(0)
    a = rng.uniform(-half, half, n)
    b = rng.uniform(-half, half, n)
    c, s = math.cos(yaw), math.sin(yaw)
    x = center[0] + c * a - s * b
    y = center[1] + s * a + c * b
    return np.stack([x, y], axis=1)


def test_yaw_axis_aligned():
    # 边与世界 x 轴对齐 → yaw ≈ 0
    yaw, rel = gp.yaw_from_points(_square_top((0.40, 0.00), 0.0))
    assert rel
    assert abs(yaw) < math.radians(1.0), math.degrees(yaw)


def test_yaw_15deg():
    yaw, rel = gp.yaw_from_points(_square_top((0.37, 0.18), math.radians(15)))
    assert rel
    assert abs(yaw - math.radians(15)) < math.radians(1.0), math.degrees(yaw)


def test_yaw_30deg():
    yaw, rel = gp.yaw_from_points(_square_top((0.30, -0.10), math.radians(30)))
    assert rel
    assert abs(yaw - math.radians(30)) < math.radians(1.0), math.degrees(yaw)


def test_yaw_45deg():
    # 转了 45° → 归一化后是 +45° 或 -45°（两者等价）
    yaw, rel = gp.yaw_from_points(_square_top((0.37, 0.18), math.pi / 4))
    assert rel
    assert abs(abs(yaw) - math.pi / 4) < math.radians(1.5), math.degrees(yaw)


def test_yaw_90deg_equiv():
    # 正方形 90° 旋转对称：yaw 90° 与 0° 估出来应一致
    y0, _ = gp.yaw_from_points(_square_top((0.3, 0.0), 0.0))
    y90, _ = gp.yaw_from_points(_square_top((0.3, 0.0), math.pi / 2))
    assert abs(y0 - y90) < math.radians(1.5)


def test_yaw_normalized_to_halfpi():
    # 任何角度估计出来都落在 (-45°, 45°]
    for deg in (0, 15, 40, 75, 120, 175, 200):
        yaw, _ = gp.yaw_from_points(_square_top((0.3, 0.0), math.radians(deg)))
        assert -math.pi / 4 - 1e-6 <= yaw <= math.pi / 4 + 1e-6, deg


def test_yaw_unreliable_on_circle():
    # 圆形点云没有「边」→ 任何角度外接矩形面积都一样 → 必须判不可靠
    rng = np.random.default_rng(0)
    t = rng.uniform(0, 2 * math.pi, 500)
    r = 0.022 * np.sqrt(rng.uniform(0, 1, 500))      # 圆盘内均匀
    pts = np.stack([r * np.cos(t), r * np.sin(t)], axis=1)
    _, rel = gp.yaw_from_points(pts)
    assert rel is False


def test_yaw_unreliable_when_too_few_points():
    yaw, rel = gp.yaw_from_points(np.array([[0, 0], [1, 0]], float))
    assert rel is False
    assert yaw == 0.0


def test_grasp_orientation_orthonormal_and_down():
    # R_des 必须正交（右手系），且第 3 列（指尖方向）朝下 (0,0,-1)
    for yaw in (0.0, math.pi / 4, math.pi / 2):
        R = gp.grasp_orientation(yaw)
        assert R.shape == (3, 3)
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-9)
        assert abs(np.linalg.det(R) - 1.0) < 1e-9
        assert np.allclose(R[:, 2], [0, 0, -1], atol=1e-9)
    # yaw=0 时必须恰好等于 pick_live.R_DES（两指沿世界 y 开合、指尖朝下）：
    # 这样 R_DES ↔ R(yaw) 只是绕 z 轴转 yaw，姿态插值不会多转 180°。
    R_des = np.array([[-1.0, 0.0, 0.0],
                      [0.0, 1.0, 0.0],
                      [0.0, 0.0, -1.0]])
    assert np.allclose(gp.grasp_orientation(0.0), R_des, atol=1e-9)
    # 手指开合方向（第 1 列）沿 yaw+90°：z 分量为 0，x/y 分量 = (-sin, cos)
    R = gp.grasp_orientation(math.radians(30))
    assert abs(R[2, 1]) < 1e-9
    assert np.allclose(R[:2, 1], [-math.sin(math.radians(30)), math.cos(math.radians(30))],
                       atol=1e-9)


def test_grasp_pose_position_and_lift():
    center = np.array([0.40, 0.0, 0.082])
    pos, _ = gp.grasp_pose(center, 0.0)
    assert np.allclose(pos, center, atol=1e-12)
    pos_lift, _ = gp.grasp_pose(center, 0.0, dz_lift=0.05)
    assert np.allclose(pos_lift, center + [0, 0, 0.05], atol=1e-12)


def test_approach_above():
    center = np.array([0.37, 0.18, 0.082])
    pos, R = gp.approach(center, 0.0)
    assert np.allclose(pos, center + [0, 0, gp.APPROACH_H], atol=1e-12)
    _, Rg = gp.grasp_pose(center, 0.0)
    assert np.allclose(R, Rg, atol=1e-12)


def test_from_detection():
    # 真实点云形状（均匀正方形）→ yaw≈0，姿态指尖朝下
    pts2 = _square_top((0.40, 0.0), 0.0)
    top_pts = np.column_stack([pts2, np.full(pts2.shape[0], 0.044)])
    d = {"center": np.array([0.40, 0.0, 0.022]), "pts": top_pts}
    pos, R, yaw, rel = gp.from_detection(d)
    assert rel
    assert abs(yaw) < math.radians(1.0), math.degrees(yaw)
    assert np.allclose(pos, [0.40, 0.0, 0.022], atol=1e-12)
    assert np.allclose(R[:, 2], [0, 0, -1], atol=1e-9)


def test_from_detection_rotated():
    # 方块转了 30°：位姿的「两指开合方向」（R 的第 1 列）应跟着转到 yaw+90°
    yaw_true = math.radians(30)
    pts2 = _square_top((0.40, 0.0), yaw_true)
    top_pts = np.column_stack([pts2, np.full(pts2.shape[0], 0.044)])
    d = {"center": np.array([0.40, 0.0, 0.022]), "pts": top_pts}
    _, R, yaw, rel = gp.from_detection(d)
    assert rel
    assert abs(yaw - yaw_true) < math.radians(1.0), math.degrees(yaw)
    assert np.allclose(R[:2, 1], [-math.sin(yaw_true), math.cos(yaw_true)], atol=0.02)


def test_slerp_endpoints_and_orthonormal():
    R0 = gp.grasp_orientation(0.0)
    R1 = gp.grasp_orientation(math.radians(40))
    assert np.allclose(gp.slerp_rotation(R0, R1, 0.0), R0, atol=1e-9)
    assert np.allclose(gp.slerp_rotation(R0, R1, 1.0), R1, atol=1e-9)
    Rm = gp.slerp_rotation(R0, R1, 0.5)
    assert np.allclose(Rm @ Rm.T, np.eye(3), atol=1e-9)
    assert abs(np.linalg.det(Rm) - 1.0) < 1e-9


def test_slerp_half_way_is_half_angle():
    # yaw 0° → 40° 的中点是 20°，且指尖方向全程不变（只绕 z 转）
    R0 = gp.grasp_orientation(0.0)
    R1 = gp.grasp_orientation(math.radians(40))
    Rm = gp.slerp_rotation(R0, R1, 0.5)
    yaw_m = math.atan2(-Rm[0, 1], Rm[1, 1])
    assert abs(yaw_m - math.radians(20)) < math.radians(0.5), math.degrees(yaw_m)
    assert np.allclose(Rm[:, 2], [0, 0, -1], atol=1e-9)


def test_slerp_constant_and_shortest_arc():
    R = gp.grasp_orientation(math.radians(25))
    assert np.allclose(gp.slerp_rotation(R, R, 0.3), R, atol=1e-9)
    # -40° → +40° 也应走 80° 的最短弧（中点落在 0° 附近），而不是绕到 140°
    Ra = gp.grasp_orientation(math.radians(-40))
    Rb = gp.grasp_orientation(math.radians(40))
    Rm = gp.slerp_rotation(Ra, Rb, 0.5)
    yaw_m = math.atan2(-Rm[0, 1], Rm[1, 1])
    assert abs(yaw_m) < math.radians(0.5), math.degrees(yaw_m)


def _main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in tests:
        fn()
        print("PASS", fn.__name__)
    print("全部 %d 个用例通过" % len(tests))


if __name__ == "__main__":
    _main()
