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


def _square_top(center, yaw, half=0.022, n=40, jitter=0.0):
    """造一个有明显主方向的顶面点云：沿方块某条边的方向（局部 a 轴）拉一条直线，
    垂直方向（b 轴）为零，从而点云协方差主特征值远大于次特征值 → yaw 可靠。"""
    a = np.linspace(-half, half, n)          # 沿边方向：跨整个边长
    b = np.zeros(n)                          # 垂直方向：严格贴在边上（一条直线）
    c, s = math.cos(yaw), math.sin(yaw)
    x = center[0] + c * a - s * b
    y = center[1] + s * a + c * b
    if jitter:
        x += rng.normal(0, jitter, n)
        y += rng.normal(0, jitter, n)
    return np.stack([x, y], axis=1)


def test_yaw_axis_aligned():
    # 边与世界 x 轴对齐 → yaw ≈ 0
    pts = _square_top((0.40, 0.00), 0.0)
    yaw, rel = gp.yaw_from_points(pts)
    assert rel
    assert abs(yaw) < 1e-6


def test_yaw_45deg():
    # 转了 45° → yaw ≈ π/4
    pts = _square_top((0.37, 0.18), math.pi / 4)
    yaw, rel = gp.yaw_from_points(pts)
    assert rel
    assert abs(yaw - math.pi / 4) < 1e-6


def test_yaw_90deg_equiv():
    # 90° 旋转等价（正方形对称）：yaw 90° 与 0° 归一化后一致
    pts0 = _square_top((0.3, 0.0), 0.0)
    pts90 = _square_top((0.3, 0.0), math.pi / 2)
    y0, _ = gp.yaw_from_points(pts0)
    y90, _ = gp.yaw_from_points(pts90)
    assert abs(((y0 - y90 + math.pi / 2) % math.pi) - math.pi / 2) < 1e-6 or \
        abs(y0 - y90) < 1e-6


def test_yaw_normalized_to_halfpi():
    # 任何角度估计出来都落在 (-45°, 45°]
    for deg in (0, 15, 80, 120, 175, 200):
        pts = _square_top((0.3, 0.0), math.radians(deg))
        yaw, _ = gp.yaw_from_points(pts)
        assert -math.pi / 4 - 1e-6 <= yaw <= math.pi / 4 + 1e-6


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
    # 开合方向沿 yaw：第 0 列 z 分量为 0，且 x/y 分量 = (cos, sin)
    R = gp.grasp_orientation(math.radians(30))
    assert abs(R[2, 0]) < 1e-9
    assert np.allclose(R[:2, 0], [math.cos(math.radians(30)), math.sin(math.radians(30))],
                       atol=1e-9)


def test_grasp_pose_position_and_lift():
    center = np.array([0.40, 0.0, 0.082])
    pos, R = gp.grasp_pose(center, 0.0)
    assert np.allclose(pos, center, atol=1e-12)
    pos_lift, _ = gp.grasp_pose(center, 0.0, dz_lift=0.05)
    assert np.allclose(pos_lift, center + [0, 0, 0.05], atol=1e-12)


def test_approach_above():
    center = np.array([0.37, 0.18, 0.082])
    pos, R = gp.approach(center, 0.0)
    assert np.allclose(pos, center + [0, 0, gp.APPROACH_H], atol=1e-12)
    # 姿态应该和抓取姿态一致（只是位置抬高）
    _, Rg = gp.grasp_pose(center, 0.0)
    assert np.allclose(R, Rg, atol=1e-12)


def test_from_detection():
    pts = _square_top((0.40, 0.0), 0.0)
    # 把 (x,y) 拉伸成 (N,3) 顶面点云，z 顶面高度 0.044（方块半高 0.022 → 中心 z=0.022）
    top_pts = np.column_stack([pts, np.full(pts.shape[0], 0.044)])
    d = {"center": np.array([0.40, 0.0, 0.022]), "pts": top_pts}
    pos, R, yaw, rel = gp.from_detection(d)
    assert rel
    assert abs(yaw) < 1e-6
    assert np.allclose(pos, [0.40, 0.0, 0.022], atol=1e-12)
    assert np.allclose(R[:, 2], [0, 0, -1], atol=1e-9)


def _main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in tests:
        fn()
        print("PASS", fn.__name__)
    print("全部 %d 个用例通过" % len(tests))


if __name__ == "__main__":
    _main()
