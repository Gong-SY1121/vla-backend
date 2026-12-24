"""look.py —— 机械臂的"眼睛"：离屏拍一张俯视照片，认出六种颜色方块在桌上的位置。

为什么单独一个文件：
    pick_live.py 是"手和剧本"，这个文件只管"看"。它不打开窗口，只借用 MuJoCo 的
    离屏渲染在后台画一张图（WSL 没有显卡，靠 egl_patch.py 的补丁才能画）。

用到的三个量：
    1. 拍图：mujoco.Renderer(model, 高, 宽) → 一张 480×640 的 RGB 图
    2. 换坐标：每个像素发出一条射线，打在方块顶面高度 z=0.044 的平面上，
       得到这个像素对应的桌面坐标 (x, y)
    3. 认颜色：把像素按"色相"分给六种颜色，同一颜色的像素取平均 → 方块中心
"""
import egl_patch                      # 必须在 import mujoco 之前：无显卡时改用 Mesa 软件渲染
import math
import os
import numpy as np
import mujoco

# ---------- 相机参数（俯视，固定不动） ----------
LOOK_W, LOOK_H = 640, 480             # 照片宽、高（像素）
LOOK_CAM = dict(lookat=(0.34, 0.0, 0.02),   # 镜头对着桌上哪一点
                distance=1.15,               # 镜头离那点多远（米）
                azimuth=90,                  # 水平转多少度（90 = 从机器人正后方看过去）
                elevation=-89.5)             # 俯视角度（-90 = 正上方垂直往下）

# 拍照时的手势：底座转 180°，把整条手臂转到身后，免得挡住镜头
LOOK_POSE = np.array([np.pi, -0.3, 0.0, -1.6, 0.0, 1.6, 0.785])

CUBE_TOP_Z = 0.044                    # 方块顶面高度 = 中心 0.022 + 半高 0.022

# 六种颜色"拍出来"的色相（0~360° 的色环角度）。不是抄 my_scene.xml 里的 rgba 数值，
# 而是实测渲染结果：高光会把颜色洗淡，色相会跑偏（例如 purple 从 270° 跑到 300°）。
HUES = {"red": 0.0, "yellow": 60.0, "green": 152.0,
        "cyan": 180.0, "blue": 202.0, "purple": 300.0}
HUE_TOL = 30.0                        # 色相允许偏差多少度
U0_SHIFT = 0.0375                     # 实测：镜头正对的那一点比图像中心偏左 3.75%×高度


# ---------- 1. 拍图 ----------
def shoot(model, data):
    """离屏渲染一张照片。返回 (图像 0~255, 相机参数)"""
    renderer = mujoco.Renderer(model, LOOK_H, LOOK_W)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = LOOK_CAM["lookat"]
    cam.distance = LOOK_CAM["distance"]
    cam.azimuth = LOOK_CAM["azimuth"]
    cam.elevation = LOOK_CAM["elevation"]
    renderer.update_scene(data, cam)
    img = np.array(renderer.render())
    c = renderer.scene.camera[0]
    cam_args = (np.array(c.pos, float), np.array(c.forward, float), np.array(c.up, float))
    renderer.close()
    return img, cam_args


# ---------- 2. 像素 → 桌面坐标 ----------
def pixel_to_table(model, cam_args):
    """给每个像素算一个桌面坐标 (X, Y)：从镜头发出射线，打在 z=0.044 的平面上"""
    pos, fwd, up = cam_args
    fwd = fwd / np.linalg.norm(fwd)
    up = up / np.linalg.norm(up)
    right = np.cross(fwd, up)
    right /= np.linalg.norm(right)
    f = 0.5 * LOOK_H / math.tan(math.radians(model.vis.global_.fovy) / 2)   # 焦距(像素)
    u, v = np.meshgrid(np.arange(LOOK_W), np.arange(LOOK_H))
    u0 = LOOK_W / 2 - U0_SHIFT * LOOK_H
    dirs = (right[None, None, :] * ((u - u0) / f)[..., None]
            + up[None, None, :] * ((LOOK_H / 2 - v) / f)[..., None]
            + fwd[None, None, :])
    t = (CUBE_TOP_Z - pos[2]) / dirs[..., 2]
    return pos[0] + t * dirs[..., 0], pos[1] + t * dirs[..., 1]


# ---------- 3. 认颜色 ----------
def detect(img, Xw, Yw):
    """按色相把像素分给六种颜色，每种颜色取平均 → 方块中心坐标"""
    rgb = img.astype(float) / 255
    mx = rgb.max(2)
    mn = rgb.min(2)
    r_, g_, b_ = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    dmax = mx - mn + 1e-9
    hue = np.where(mx == r_, ((g_ - b_) / dmax) % 6,
                   np.where(mx == g_, (b_ - r_) / dmax + 2, (r_ - g_) / dmax + 4)) * 60

    dh = np.abs(hue[..., None] - np.array(list(HUES.values()))[None, None, :])
    dh = np.minimum(dh, 360 - dh)
    nearest = dh.argmin(2)                        # 每个像素最接近哪种颜色的色相
    margin = dh.min(2)                            # 差多少度

    on_table = ((Xw > 0.22) & (Xw < 0.46) & (np.abs(Yw) < 0.42)   # 只看桌面范围
                & ((mx - mn) > 0.12) & (mx > 0.30)                 # 排除灰白色（桌面、天空）
                & (margin < HUE_TOL))

    found = {}
    for k, name in enumerate(HUES):
        mask = on_table & (nearest == k)
        if mask.sum() < 80:                       # 像素太少，当作没看见
            continue
        vals = mx[mask]
        top = vals >= np.percentile(vals, 55)     # 只留最亮的那部分 = 顶面（避开侧面阴影）
        xs = Xw[mask][top]
        ys = Yw[mask][top]
        found[name] = np.array([xs.mean(), ys.mean(), 0.022])
    return found


def look_cubes(model, data):
    """拍一张 → 认出六个方块 → 返回 ({颜色: 中心坐标}, 照片)"""
    q_keep = data.qpos[:7].copy()                 # 记下手现在的位置
    data.qpos[:7] = LOOK_POSE                     # 把手挪到身后
    mujoco.mj_forward(model, data)
    img, cam_args = shoot(model, data)
    data.qpos[:7] = q_keep                        # 手放回原位
    mujoco.mj_forward(model, data)
    Xw, Yw = pixel_to_table(model, cam_args)
    return detect(img, Xw, Yw), img


if __name__ == "__main__":
    # 单独运行：拍一张照片存成 look.png，并打印"拍到的"和"真实的"差多少
    from PIL import Image
    import pick_live as P
    model = mujoco.MjModel.from_xml_path(P.MODEL_PATH)
    data = mujoco.MjData(model)
    P.reset_pose(model, data)
    cubes, img = look_cubes(model, data)
    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "look.png")
    Image.fromarray(img).save(out_path)
    print("照片已保存 %s" % out_path)
    print("%-8s %-26s %-22s %s" % ("颜色", "拍到的位置", "真实位置", "偏差"))
    for name in HUES:
        gt = data.xpos[model.body("cube_" + name).id]
        if name in cubes:
            p = cubes[name]
            print("%-8s (%.4f, %.4f)          (%.3f, %.3f)      %5.1f mm"
                  % (name, p[0], p[1], gt[0], gt[1],
                     1000 * np.hypot(p[0] - gt[0], p[1] - gt[1])))
        else:
            print("%-8s 没认出" % name)
