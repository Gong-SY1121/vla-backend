"""depth.py —— MuJoCo 离屏 RGB-D 渲染 + 深度单位自检

为什么需要自检：
  MuJoCo 的 Renderer 开 enable_depth_rendering() 后，render() 返回 (H, W) float32。
  新版（3.x 后期 / 4.x）文档与实测口径是：
    - 单位米，沿相机光轴方向的 z 深度（不是到相机的欧氏距离）；
    - 没有几何的像素（天空）= vis.map.zfar * stat.extent。
  但早期版本返回的是 [0,1] 的归一化深度，不同版本行为变过。
  所以这里不假设单位：每次拍照都拿「桌面 z=0 这个已知平面」当标尺，
  用相机几何算出每个像素打到桌面应有的深度 d_plane，和实际深度一比就得到比例 k。
    - k ≈ 1：本来就是米；
    - k 是别的常数（比如 ≈1150）：原始值是归一化的，乘 k 就变米；
    - 各像素比例散得很厉害：说明深度不是线性 z，自检直接判失败（ok=False）。
  最后还会把换算后的整张深度图反投影回去，验证桌面像素是否真的落回 z≈0。

相机位姿取「左右眼平均」而不是 scene.camera[0]：
  MuJoCo 的 scene.camera 有两个（left/right），离屏单目渲染（render_gl3.c 的 setView，
  view=-1）用的是 mjv_averageCamera(camera[0], camera[1])。而 mjv_updateCamera 里
    camera[0].pos = 眼位 - (ipd/2) * right      （左眼）
    camera[1].pos = 眼位 + (ipd/2) * right      （右眼）
  ipd 默认 0.068m，只取 camera[0] 会让相机沿 right 偏 34mm——在 1.15m 俯视、
  f≈579px 下就是 17.5px 的系统偏移（旧代码 U0_SHIFT=0.0375*H 抵的就是它）。
  所以这里统一取两只眼睛的平均，见 mono_camera_pose()。
"""
import numpy as np

from geometry import PinholeCamera

# 桌面顶面：my_scene.xml 里 table_top 顶面在 z=0，x∈[-0.37,0.47]，y∈[-0.62,0.62]
TABLE_Z = 0.0
TABLE_X = (-0.37, 0.47)
TABLE_Y = (-0.62, 0.62)
INNER_MARGIN = 0.04          # 校准用「桌面内侧」时四边各缩进的米数，避开桌沿
TABLE_TOL = 0.004            # 验证时允许的桌面高度残差（米）
MIN_CAND = 200               # 至少要这么多桌面像素才敢校准


def bg_depth(model):
    """没有几何的像素在深度图里的值（米）：zfar * extent"""
    return float(model.vis.map.zfar * model.stat.extent)


def mono_camera_pose(cam0, cam1):
    """左右眼两个 GL 相机 -> 单目渲染实际用的位姿（与 mjv_averageCamera 一致：逐分量取平均）。

    cam0 / cam1 各是 (pos, forward, up) 三元组（numpy 数组或长度 3 的序列均可）。
    返回 (pos, forward, up)，都是 (3,) float 数组。
    """
    p0, f0, u0 = (np.asarray(v, dtype=float).reshape(3) for v in cam0)
    p1, f1, u1 = (np.asarray(v, dtype=float).reshape(3) for v in cam1)
    return 0.5 * (p0 + p1), 0.5 * (f0 + f1), 0.5 * (u0 + u1)


def render_rgbd(model, data, cam, width, height):
    """同一个 Renderer 里依次渲染 RGB 和深度。

    cam 原样传给 renderer.update_scene（MjvCamera 对象 / 相机 id / 相机名字都行）。
    返回 (rgb, depth_raw, pinhole)：
      rgb        (H, W, 3) uint8
      depth_raw  (H, W) float32，原始深度（单位由 calibrate_depth 自检）
      pinhole    geometry.PinholeCamera，用渲染时的真实相机位姿构造
    """
    import mujoco   # 放在函数里：这样本模块的 calibrate_depth 不依赖 MuJoCo，可单测

    renderer = mujoco.Renderer(model, height, width)
    try:
        renderer.update_scene(data, cam)
        rgb = np.array(renderer.render())

        # 取渲染器实际用的相机位姿（世界系）：左右眼取平均（单目渲染就是两只眼的平均）
        cams = renderer.scene.camera
        c0 = (cams[0].pos, cams[0].forward, cams[0].up)
        try:
            c1 = (cams[1].pos, cams[1].forward, cams[1].up)
        except (IndexError, TypeError):
            c1 = c0
        pos, fwd, up = mono_camera_pose(c0, c1)
        pinhole = PinholeCamera(pos, fwd, up, width, height,
                                float(model.vis.global_.fovy))

        renderer.enable_depth_rendering()
        renderer.update_scene(data, cam)
        depth_raw = np.array(renderer.render(), dtype=np.float32)
        renderer.disable_depth_rendering()
    finally:
        renderer.close()
    return rgb, depth_raw, pinhole


def calibrate_depth(depth_raw, cam, bg=None, z_plane=TABLE_Z,
                    x_range=TABLE_X, y_range=TABLE_Y):
    """用桌面 z=z_plane 平面做标尺，自检深度单位并换算成米。返回 (depth_m, info)。

    步骤：
      1) 每个像素的视线方向 dirs（相机系 z 分量 = 1）：打到桌面平面的相机系深度
         d_plane = (z_plane - pos_z) / dirs_z；
      2) 只取视线打在桌面「内侧」的像素（避开桌沿外的地面/背景），
         算比例 r = d_plane / depth_raw，桌面像素占绝大多数 → 取中位数 k；
      3) depth_m = depth_raw * k；
      4) 验证：整图用 depth_m 反投影，统计「几何上该落在桌面上」的像素里，
         有多少真的落回 z_plane ±4mm（support），高度残差 rms 多大。
    """
    depth_raw = np.asarray(depth_raw, dtype=np.float64)
    if depth_raw.shape != (cam.height, cam.width):
        raise ValueError("深度图尺寸 %s 与相机 %dx%d 不符"
                         % (depth_raw.shape, cam.width, cam.height))

    dirs = cam.ray_dirs()                         # (H, W, 3)，世界系
    dz = dirs[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        d_plane = (z_plane - cam.pos[2]) / dz     # 视线打到桌面时的相机系深度
        px = cam.pos[0] + d_plane * dirs[..., 0]  # 桌面交点的 x、y
        py = cam.pos[1] + d_plane * dirs[..., 1]

    valid = np.isfinite(depth_raw) & (depth_raw > 0)
    if bg is not None:
        valid &= depth_raw < 0.999 * bg           # 排除天空/背景像素

    looks_down = np.isfinite(d_plane) & (d_plane > 0) & (dz < -0.2)
    ix0, ix1 = x_range[0] + INNER_MARGIN, x_range[1] - INNER_MARGIN
    iy0, iy1 = y_range[0] + INNER_MARGIN, y_range[1] - INNER_MARGIN
    cand = (valid & looks_down
            & (px > ix0) & (px < ix1) & (py > iy0) & (py < iy1))
    n_cand = int(cand.sum())
    if n_cand < MIN_CAND:
        raise RuntimeError("深度自检失败：可用来校准的桌面像素只有 %d 个（至少需要 %d）"
                           % (n_cand, MIN_CAND))

    ratios = d_plane[cand] / depth_raw[cand]
    scale = float(np.median(ratios))
    depth_m = depth_raw * scale

    # 验证：整图反投影后，桌面像素是否落回 z_plane 附近
    P = cam.unproject_image(depth_m)
    z = P[..., 2]
    on_plane = (valid & looks_down & (np.abs(z - z_plane) < TABLE_TOL)
                & (P[..., 0] > x_range[0]) & (P[..., 0] < x_range[1])
                & (P[..., 1] > y_range[0]) & (P[..., 1] < y_range[1]))
    should_be_table = (valid & looks_down
                       & (px > x_range[0]) & (px < x_range[1])
                       & (py > y_range[0]) & (py < y_range[1]))
    n_table = int(on_plane.sum())
    support = n_table / max(int(should_be_table.sum()), 1)

    if n_table:
        z_err = z[on_plane] - z_plane
        z_rms = float(np.sqrt(np.mean(z_err ** 2)))
        z_p95 = float(np.percentile(np.abs(z_err), 95))
    else:
        z_rms = z_p95 = float("inf")

    mad = float(np.median(np.abs(ratios - scale)))
    info = {
        "scale": scale,                 # 原始深度 → 米 的比例（≈1 表示本来就是米）
        "n_cand": n_cand,
        "n_table": n_table,
        "support": support,             # 该落桌面的像素里，真的落回桌面的比例
        "z_rms_mm": z_rms * 1000,       # 桌面高度残差 rms（毫米）
        "z_p95_mm": z_p95 * 1000,
        "rel_spread": 1.4826 * mad / max(abs(scale), 1e-12),
        "bg_depth": bg,
        "ok": bool(z_rms < 0.003 and support > 0.3),
    }
    return depth_m, info
