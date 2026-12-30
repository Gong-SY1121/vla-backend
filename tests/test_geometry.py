"""tests/test_geometry.py —— 相机几何 + 深度自检标定 的纯 numpy 单测

不需要 MuJoCo、不需要 GPU、不联网，Windows / WSL 都能跑：
    python tests/test_geometry.py
装了 pytest 之后也可以：
    pytest tests/test_geometry.py -q
"""
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIM = os.path.join(ROOT, "sim")
if SIM not in sys.path:
    sys.path.insert(0, SIM)

from geometry import PinholeCamera   # noqa: E402
import depth as depth_mod            # noqa: E402  （calibrate_depth 不 import mujoco，可直接测）


def _topdown_cam():
    """正上方俯视相机：z 轴朝下看，图像上方对应世界 +y。"""
    return PinholeCamera(pos=(0.0, 0.0, 2.0), forward=(0.0, 0.0, -1.0),
                         up=(0.0, 1.0, 0.0), width=640, height=480, fovy_deg=45.0)


def _tilted_cam():
    """斜着看桌面的相机（约俯仰 62°，从 -y 一侧看向桌面中心 (0.30, 0)），验证一般姿态。"""
    return PinholeCamera(pos=(0.30, -0.60, 1.15), forward=(0.0, 0.60, -1.15),
                         up=(0.0, 0.0, 1.0), width=640, height=480, fovy_deg=45.0)


def test_intrinsics_and_pixel_center():
    cam = _topdown_cam()
    # fovy=45°, H=480 → fx = 240 / tan(22.5°)
    assert abs(cam.fx - 240.0 / math.tan(math.radians(22.5))) < 1e-9
    assert (cam.cx, cam.cy) == (320.0, 240.0)
    U, V = cam.pixel_grid()
    assert U.shape == (480, 640)
    # 像素中心在 +0.5：左上角像素中心是 (0.5, 0.5)，右下角是 (639.5, 479.5)
    assert U[0, 0] == 0.5 and V[0, 0] == 0.5
    assert U[-1, -1] == 639.5 and V[-1, -1] == 479.5


def test_projection_semantics():
    cam = _topdown_cam()
    # 光轴上、深 2m 的点 → 图像正中心
    u, v, z = cam.project((0.0, 0.0, 0.0))
    assert abs(u - 320.0) < 1e-9 and abs(v - 240.0) < 1e-9 and abs(z - 2.0) < 1e-9
    # 世界 +x → 图像右边（u 变大）；世界 +y → 图像上边（v 变小）
    u1, v1, _ = cam.project((2.0 * math.tan(math.radians(22.5)), 0.0, 0.0))
    assert abs(u1 - 560.0) < 1e-6 and abs(v1 - 240.0) < 1e-6     # 竖直半视场对应 ±240px
    u2, v2, _ = cam.project((0.0, 2.0 * math.tan(math.radians(22.5)), 0.0))
    assert abs(u2 - 320.0) < 1e-6 and abs(v2 - 0.0) < 1e-6
    # 相机背后的点 z < 0
    _, _, z_back = cam.project((0.0, 0.0, 3.0))
    assert z_back < 0


def test_roundtrip_project_unproject():
    for cam in (_topdown_cam(), _tilted_cam()):
        rng = np.random.default_rng(0)
        # 在相机前方 0.5~2.5m 的视锥里随机取点
        a = rng.uniform(-0.4, 0.4, 200)
        b = rng.uniform(-0.3, 0.3, 200)
        t = rng.uniform(0.5, 2.5, 200)
        pts = cam.pos + t[:, None] * cam.forward + a[:, None] * cam.right + b[:, None] * cam.up
        u, v, z = cam.project(pts)
        back = cam.unproject(u, v, z)
        assert np.allclose(back, pts, atol=1e-9), "project→unproject 往返误差过大"


def test_unproject_image_matches_unproject():
    cam = _topdown_cam()
    rng = np.random.default_rng(1)
    depth = rng.uniform(1.5, 3.0, size=(480, 640))
    P = cam.unproject_image(depth)
    U, V = cam.pixel_grid()
    P2 = cam.unproject(U, V, depth)
    assert P.shape == (480, 640, 3)
    assert np.allclose(P, P2, atol=1e-12)
    # 深度就是相机系 z：反投影点的深度应等于输入
    p_rel = P - cam.pos
    assert np.allclose(p_rel @ cam.R[:, 2], depth, atol=1e-9)


def test_plane_grid_roundtrip():
    cam = _topdown_cam()
    Xw, Yw = cam.plane_grid(0.0)
    # 每个像素的平面交点，投回图像应该回到该像素中心
    u, v, z = cam.project(np.stack([Xw, Yw, np.zeros_like(Xw)], axis=-1))
    U, V = cam.pixel_grid()
    assert z.min() > 0
    assert np.allclose(u, U, atol=1e-9) and np.allclose(v, V, atol=1e-9)
    # 倾斜相机往上看时打到平面的深度也应有正值；平面在相机身后则返回 nan
    Xw2, Yw2 = cam.plane_grid(5.0)            # 平面在相机上面（背后）
    assert np.isnan(Xw2).all() and np.isnan(Yw2).all()


def test_up_vector_orthogonalized():
    # 传入不严格垂直的 up 也能得到正交相机系
    cam = PinholeCamera(pos=(0, 0, 2), forward=(0, 0, -1), up=(0.2, 1.0, 0.3),
                        width=640, height=480, fovy_deg=45.0)
    assert abs(np.dot(cam.forward, cam.up)) < 1e-12
    assert abs(np.dot(cam.right, cam.forward)) < 1e-12
    assert abs(np.dot(cam.right, cam.up)) < 1e-12
    assert abs(np.linalg.norm(cam.right) - 1) < 1e-12


def _synth_depth(cam, raw_scale=1.0):
    """合成一张"桌面 z=0 + 中间一块 44mm 高的方块顶面"的深度图。返回 (raw_depth, 方块掩码, 真值深度)"""
    h, w = cam.height, cam.width
    dirs = cam.ray_dirs()
    d_table = (0.0 - cam.pos[2]) / dirs[..., 2]
    d_top = (0.044 - cam.pos[2]) / dirs[..., 2]
    box = np.zeros((h, w), bool)
    box[h // 3: h // 3 + 40, w // 2: w // 2 + 40] = True
    depth_true = np.where(box, d_top, d_table)
    return depth_true * raw_scale, box, depth_true


def test_calibrate_depth_meters():
    cam = _topdown_cam()
    raw, box, true = _synth_depth(cam, raw_scale=1.0)
    depth_m, info = depth_mod.calibrate_depth(raw, cam)
    assert abs(info["scale"] - 1.0) < 1e-9, "深度本来就是米时 scale 应 ≈1"
    assert info["ok"], info
    # 桌面区域（非方块）换算后应与真值一致
    assert np.allclose(depth_m[~box], true[~box], atol=1e-9)
    assert info["z_rms_mm"] < 0.05, info


def test_calibrate_depth_normalized_input():
    # 模拟"归一化深度"的旧版行为：原始值 = 真值 × 0.001，自检应算出 scale≈1000 并还原成米
    cam = _topdown_cam()
    raw, box, true = _synth_depth(cam, raw_scale=0.001)
    depth_m, info = depth_mod.calibrate_depth(raw, cam, bg=35.0)
    assert abs(info["scale"] - 1000.0) < 1e-6, info
    assert info["ok"], info
    assert np.allclose(depth_m[~box], true[~box], atol=1e-6)
    assert np.allclose(depth_m[box], true[box], atol=1e-6)


def test_calibrate_depth_rejects_nonlinear():
    # 深度不是线性 z（例如 1/z）时，自检不该说 ok。
    # 注意要用倾斜相机：正俯视时整张桌面深度相同（都等于相机高度），1/z 退化成常数，测不出来。
    cam = _tilted_cam()
    dirs = cam.ray_dirs()
    d_table = (0.0 - cam.pos[2]) / dirs[..., 2]
    valid = np.isfinite(d_table) & (d_table > 0)
    raw = np.where(valid, 1.0 / np.where(valid, d_table, 1.0), 0.0)
    _, info = depth_mod.calibrate_depth(raw, cam)
    assert not info["ok"], "非线性深度不应通过自检: %r" % (info,)


def test_calibrate_depth_tilted_camera():
    cam = _tilted_cam()
    # 倾斜相机：投影到桌面上的可见区域有限，合成深度图时仍按每像素视线打到 z=0 计算
    dirs = cam.ray_dirs()
    d_table = (0.0 - cam.pos[2]) / dirs[..., 2]
    raw = np.where(np.isfinite(d_table) & (d_table > 0), d_table, 0.0).astype(np.float64)
    # 这个倾斜相机视锥可能没覆盖整个桌面、但覆盖了足够多内侧像素
    depth_m, info = depth_mod.calibrate_depth(raw, cam)
    assert abs(info["scale"] - 1.0) < 1e-9
    assert info["ok"], info
    assert np.allclose(depth_m, raw, atol=1e-9)


def test_mono_camera_pose_cancels_ipd():
    # 单目渲染用的是左右眼平均：左眼在 -ipd/2*right、右眼在 +ipd/2*right，
    # 平均回来必须正好是眼位（沿用默认 ipd=0.068 → 半瞳距 34mm，就是之前 x 偏 -34mm 的来源）
    eye = np.array([0.34, -0.01004, 1.17])
    right = np.array([1.0, 0.0, 0.0])
    fwd = np.array([0.0, 0.008727, -0.999962])
    up = np.array([0.0, 0.999962, 0.008727])
    half_ipd = 0.068 / 2
    left = (eye - half_ipd * right, fwd, up)
    right_eye = (eye + half_ipd * right, fwd, up)
    pos, f, u = depth_mod.mono_camera_pose(left, right_eye)
    assert np.allclose(pos, eye, atol=1e-12)
    assert np.allclose(f, fwd, atol=1e-12) and np.allclose(u, up, atol=1e-12)
    # 只用左眼当相机时，反投影一个像素会沿 right 偏出 34mm —— 确认这就是当年的 bug
    pinhole_left = PinholeCamera(left[0], fwd, up, 640, 480, 45.0)
    pinhole_mono = PinholeCamera(pos, f, u, 640, 480, 45.0)
    d = 1.126
    g = pinhole_mono.unproject(350.5, 240.0, d)
    b = pinhole_left.unproject(350.5, 240.0, d)
    assert abs((g[0] - b[0]) - 0.034) < 1e-9, (g, b)     # 左眼相机解出来正好偏 -34mm
    assert abs(g[0] - 0.400) < 0.002, g                   # 单目眼位解出来对得上红色方块真值 x=0.40


def _main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in tests:
        fn()
        print("PASS", fn.__name__)
    print("全部 %d 个用例通过" % len(tests))


if __name__ == "__main__":
    _main()
