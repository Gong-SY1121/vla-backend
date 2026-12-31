"""look.py —— 机械臂的"眼睛"：离屏拍一张俯视 RGB-D 照片，用深度把方块算成 3D 位置。

为什么单独一个文件：
    pick_live.py 是"手和剧本"，这个文件只管"看"。它不打开窗口，只借用 MuJoCo 的
    离屏渲染在后台画图（WSL 没有显卡，靠 egl_patch.py 的补丁才能画）。

3D 升维之后（旧版是"像素打到 z=0.044 桌面上，高度写死 0.022"）：
    1. 拍图：depth.py 一次渲染出 RGB + 深度（米，相机系 z），并自检深度单位
    2. 反投影：geometry.PinholeCamera 把每个像素按自己的深度反投影成世界坐标 3D 点
    3. 认颜色：按色相分给六种颜色；同一颜色里只留"最高的 4mm"那层点 = 顶面
       → 顶面点云的 xy 均值 = 顶面中心；顶面 z 中位数 - 半高 = 方块中心 z
    这样不需要假设物体一定躺在桌面上：方块被抬高、叠放、或者相机换成斜视，都能定位。
"""
import egl_patch                      # 必须在 import mujoco 之前：无显卡时改用 Mesa 软件渲染
import os
import numpy as np
import mujoco

import geometry
import depth as depth_mod

# ---------- 相机参数（俯视，固定不动） ----------
LOOK_W, LOOK_H = 640, 480             # 照片宽、高（像素）
LOOK_CAM = dict(lookat=(0.08, 0.0, 0.02),   # 镜头对着桌面中心（要同时看住远端两个桌角区域）
                distance=1.62,               # 镜头离那点多远（米）：竖直能看 ±0.67m，盖住 y ±0.62 的整张桌面
                azimuth=90,                  # 水平转多少度（90 = 从机器人正后方看过去）
                elevation=-89.5)             # 俯视角度（-90 = 正上方垂直往下）

# 拍照时的手势：底座转 180°，把整条手臂转到身后，免得挡住镜头
LOOK_POSE = np.array([np.pi, -0.3, 0.0, -1.6, 0.0, 1.6, 0.785])

CUBE_HALF = 0.022                     # 方块半高 / 半边长（my_scene.xml: size 0.022 0.022 0.022）
CUBE_TOP_Z = 0.044                    # 方块放在桌面上时顶面高度（仅作参考值 / 平面兜底用）

# 六种颜色"拍出来"的色相（0~360° 的色环角度）。不是抄 my_scene.xml 里的 rgba 数值，
# 而是实测渲染结果：高光会把颜色洗淡，色相会跑偏（例如 purple 从 270° 跑到 300°）。
HUES = {"red": 0.0, "yellow": 60.0, "green": 152.0,
        "cyan": 180.0, "blue": 202.0, "purple": 300.0}
HUE_TOL = 30.0                        # 色相允许偏差多少度
TOP_SLAB = 0.004                      # 顶面选取：只留最高 z 往下 4mm 内的点
MIN_PIXELS = 80                       # 某颜色候选像素少于这个数 → 当作没看见
MIN_TOP_PIXELS = 40                   # 顶面点少于这个数 → 当作没看见

# 3D 工作区：方块可能出现的范围（覆盖整张桌面 + 高度 0~0.30m，留出远端桌角区域和叠放的余量）
WORK_X = (-0.38, 0.47)
WORK_Y = (-0.63, 0.63)
WORK_Z = (-0.02, 0.30)

# 桌角区域（my_scene.xml 里 zone_red / zone_blue 两块色板）：只是贴在桌面上的薄片（顶面 z≈1mm），
# 不是要抓的方块；颜色和红/蓝方块一样，所以认方块时按高度把这片薄薄的地面排除掉。
ZONE_Z_MAX = 0.012                    # 低于这个高度的彩色像素当作区域色板、不算方块


# ---------- 1. 拍图（RGB + 深度） ----------
def _make_mjv_camera(cfg):
    cam = mujoco.MjvCamera()
    cam.lookat[:] = cfg["lookat"]
    cam.distance = cfg["distance"]
    cam.azimuth = cfg["azimuth"]
    cam.elevation = cfg["elevation"]
    return cam


def shoot(model, data, cam_cfg=None):
    """离屏拍一张 RGB-D。返回帧字典：
        rgb         (H, W, 3) uint8
        depth       (H, W) float64，米，相机系 z 深度（已经过单位自检）
        depth_raw   (H, W) float32，渲染器吐出的原始深度
        cam         geometry.PinholeCamera（真实相机位姿 + 内参）
        depth_info  dict：深度自检结果（scale / 桌面残差 rms / support / ok）
    cam_cfg 不传就用默认俯视相机 LOOK_CAM；传 dict 可换机位（评测用）。
    """
    cfg = LOOK_CAM if cam_cfg is None else cam_cfg
    cam = _make_mjv_camera(cfg)
    rgb, depth_raw, pinhole = depth_mod.render_rgbd(model, data, cam, LOOK_W, LOOK_H)

    # 自检：自由相机的位姿必须满足 MuJoCo 公式 pos = lookat - distance * forward
    # （曾经踩过的坑：取 scene.camera[0] 拿到的是左眼，比实际渲染眼位偏了 ipd/2 = 34mm）
    az, el = np.radians(cfg["azimuth"]), np.radians(cfg["elevation"])
    fwd = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    expect = np.asarray(cfg["lookat"], float) - float(cfg["distance"]) * fwd
    off_mm = float(np.linalg.norm(pinhole.pos - expect)) * 1000
    if off_mm > 1.0:
        print("[look] 警告：相机位姿与配置不符，偏 %.1f mm（pos=%s 期望=%s）"
              % (off_mm, np.round(pinhole.pos, 4), np.round(expect, 4)))

    depth_m, info = depth_mod.calibrate_depth(depth_raw, pinhole, bg=depth_mod.bg_depth(model))
    if not info["ok"]:
        print("[look] 警告：深度自检未通过 scale=%.4f 桌面残差 rms=%.2f mm support=%.2f"
              % (info["scale"], info["z_rms_mm"], info["support"]))
    return {"rgb": rgb, "depth": depth_m, "depth_raw": depth_raw,
            "cam": pinhole, "depth_info": info}


# ---------- 2. 认颜色（像素 -> 3D 点云 -> 顶面中心） ----------
def _hue_fields(rgb):
    """rgb -> (mx, saturation, nearest 颜色下标, 色相误差 margin)"""
    img = rgb.astype(float) / 255.0
    mx = img.max(2)
    mn = img.min(2)
    r_, g_, b_ = img[..., 0], img[..., 1], img[..., 2]
    dmax = mx - mn + 1e-9
    hue = np.where(mx == r_, ((g_ - b_) / dmax) % 6,
                   np.where(mx == g_, (b_ - r_) / dmax + 2, (r_ - g_) / dmax + 4)) * 60
    dh = np.abs(hue[..., None] - np.array(list(HUES.values()))[None, None, :])
    dh = np.minimum(dh, 360 - dh)
    nearest = dh.argmin(2)
    return mx, mx - mn, nearest, dh.min(2)


def detect_verbose(rgb, depth, cam):
    """按色相分颜色 → 深度反投影 → 取顶面点 → 3D 中心。

    返回 {颜色: {"center": (x, y, z_center), "top_z": 顶面 z, "n_px": 顶面像素数,
                  "pts": (N,3) 顶面点的世界坐标, "uv": (N,2) 顶面点像素中心(u,v),
                  "rc": (N,2) 顶面点像素整数索引(行,列)}}
    """
    mx, sat, nearest, margin = _hue_fields(rgb)

    P = cam.unproject_image(depth)               # (H, W, 3) 世界坐标点云
    on_work = ((P[..., 0] > WORK_X[0]) & (P[..., 0] < WORK_X[1])
               & (P[..., 1] > WORK_Y[0]) & (P[..., 1] < WORK_Y[1])
               & (P[..., 2] > ZONE_Z_MAX) & (P[..., 2] < WORK_Z[1]))
    color_ok = (sat > 0.12) & (mx > 0.30) & (margin < HUE_TOL)
    base = on_work & color_ok

    out = {}
    for k, name in enumerate(HUES):
        mask = base & (nearest == k)
        if int(mask.sum()) < MIN_PIXELS:
            continue
        rc = np.argwhere(mask)                    # (N, 2) row, col
        pts = P[mask]                             # (N, 3)
        z = pts[:, 2]
        z_top = float(np.percentile(z, 95))       # 95 分位：对零星飞点不敏感
        slab = z >= z_top - TOP_SLAB              # 只留顶面那层点（侧面点 z 更低，自然被去掉）
        if int(slab.sum()) < MIN_TOP_PIXELS:
            continue
        top_pts = pts[slab]
        top_rc = rc[slab]
        top_uv = np.stack([top_rc[:, 1] + 0.5, top_rc[:, 0] + 0.5], axis=1)
        z_med = float(np.median(top_pts[:, 2]))
        center = np.array([top_pts[:, 0].mean(), top_pts[:, 1].mean(), z_med - CUBE_HALF])
        out[name] = {"center": center, "top_z": z_med, "n_px": int(slab.sum()),
                     "pts": top_pts, "uv": top_uv, "rc": top_rc}
    return out


def detect(rgb, depth, cam):
    """detect_verbose 的简化版：{颜色: 方块中心 (x, y, z)}。
    z 是从深度量出来的方块中心高度：放在桌面上 ≈ 0.022，被抬到 0.1m 高的台子上 ≈ 0.122。"""
    return {name: d["center"] for name, d in detect_verbose(rgb, depth, cam).items()}


# ---------- 桌角区域：从场景里读红/蓝区域的范围（给大脑排落点用） ----------
def zones_from_model(model, data=None, name_of=None):
    """读模型里名字叫 zone_<颜色> 的区域 geom，返回
        {颜色: {"center": (x, y), "half": (hx, hy), "bbox": (x0, x1, y0, y1)}}
    区域是贴在桌面上、不参与碰撞的薄片（见 my_scene.xml）；默认只用 model.geom_pos
    （区域直接写在 worldbody 里、没有旋转，所以 geom_pos 就是世界坐标）。
    data 给定时用 data.geom_xpos（能带上父 body 的变换，但不再支持旋转的区域）。
    name_of(gid) 可注入名字查询：默认用 mujoco.mj_id2name，mock 测试可传自定义函数。"""
    if name_of is None:
        def name_of(gid):
            try:
                return mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(gid)) or ""
            except Exception:
                return ""
    out = {}
    for gid in range(int(model.ngeom)):
        name = (name_of(gid) or "").strip()
        if not name.startswith("zone_"):
            continue
        color = name[len("zone_"):].strip().lower()
        if color not in HUES:
            continue
        if data is not None:
            pos = np.asarray(data.geom_xpos[gid], float)
        else:
            pos = np.asarray(model.geom_pos[gid], float)
        size = np.asarray(model.geom_size[gid], float)
        cx, cy = float(pos[0]), float(pos[1])
        hx, hy = float(size[0]), float(size[1])
        out[color] = {"center": (cx, cy), "half": (hx, hy),
                      "bbox": (cx - hx, cx + hx, cy - hy, cy + hy)}
    return out


def see(model, data, cam_cfg=None):
    """拍一张 RGB-D → 认出方块。返回 (found, rgb, frame)。
    拍照时临时把机械臂摆到 LOOK_POSE（转到身后，别挡镜头），拍完放回原姿态。"""
    q_keep = data.qpos[:7].copy()
    data.qpos[:7] = LOOK_POSE
    mujoco.mj_forward(model, data)
    try:
        frame = shoot(model, data, cam_cfg)
    finally:
        data.qpos[:7] = q_keep
        mujoco.mj_forward(model, data)
    frame["found"] = detect(frame["rgb"], frame["depth"], frame["cam"])
    return frame["found"], frame["rgb"], frame


def look_cubes(model, data):
    """拍一张 → 认出方块 → 返回 ({颜色: 中心坐标}, 照片)"""
    found, img, _frame = see(model, data)
    return found, img


if __name__ == "__main__":
    # 单独运行（在 sim 目录下，或在项目根：python sim/look.py）：
    # 拍一张照片存成 look.png，打印深度自检结果，以及每个方块 3D 位置和真值的偏差
    from PIL import Image
    import pick_live as P
    model = mujoco.MjModel.from_xml_path(P.MODEL_PATH)
    data = mujoco.MjData(model)
    P.reset_pose(model, data)
    found, img, frame = see(model, data)
    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "look.png")
    Image.fromarray(img).save(out_path)

    info = frame["depth_info"]
    print("照片已保存 %s" % out_path)
    print("深度自检: scale=%.4f  桌面残差 rms=%.2f mm  p95=%.2f mm  support=%.2f  ok=%s"
          % (info["scale"], info["z_rms_mm"], info["z_p95_mm"], info["support"], info["ok"]))
    print("%-8s %-26s %-26s %s" % ("颜色", "拍到的 3D 中心 (m)", "真实 3D 中心 (m)", "偏差 (dx, dy, dz) |d| mm"))
    for name in HUES:
        gt = np.array(data.xpos[model.body("cube_" + name).id], float)
        if name in found:
            p = found[name]
            d = (p - gt) * 1000
            print("%-8s (%.4f, %.4f, %.4f)     (%.4f, %.4f, %.4f)     (%+5.1f, %+5.1f, %+5.1f)  %.1f"
                  % (name, p[0], p[1], p[2], gt[0], gt[1], gt[2], d[0], d[1], d[2], np.linalg.norm(d)))
        else:
            print("%-8s 没认出" % name)
