"""view_3d.py —— 把 3D 定位的"效果"画出来：一张四联图 + 可选旋转 GIF。

在 WSL 的 vla-backend 环境里跑（需要 MuJoCo 离屏渲染）：
    source sim/scripts/env.sh
    python eval/view_3d.py              # 三个场景各出一张图 → outputs/look3d_{A,B,C}.png
    python eval/view_3d.py --scene B    # 只画 B（抬高 60/120mm）
    python eval/view_3d.py --scene B --gif   # 再给 B 出一张旋转 GIF（outputs/look3d_B.gif）

四联图里看什么：
  (a) 相机看到的 RGB，叠加"检测到的 3D 中心反投影回图像"（白圈）与"真值中心投影"（黑叉）
  (b) 深度图（米，相机系 z）：桌面 ≈ 1.17m，被抬高的方块更近 → 颜色更深
  (c) 世界系 3D 点云（按 RGB 上色，真实比例）：白圈 = 新方法定位的 3D 中心，
      灰三角 = 旧方法（平面假设）会放到哪，黑叉 = 真值
  (d) 每个方块 3D 误差柱状图：new（深度反投影）vs old（打到 z=0.044 平面）
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SIM = os.path.join(ROOT, "sim")
if SIM not in sys.path:
    sys.path.insert(0, SIM)

import egl_patch          # noqa: F401,E402  必须在 import mujoco 之前
import mujoco             # noqa: E402
import matplotlib         # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter   # noqa: E402

import look               # noqa: E402
import pick_live as P     # noqa: E402
import eval_3d as E       # noqa: E402

OUT_DIR = os.path.join(ROOT, "outputs")
SCENE_LABEL = {"A": "A  top-down, all cubes on table",
               "B": "B  top-down, red +60mm / blue +120mm",
               "C": "C  tilted camera (elev -70 deg), red +60mm / blue +120mm"}


def capture(model, data, cam_cfg, lift):
    """摆好场景（可抬高方块）→ 拍一帧 RGB-D → 识别 → 返回画图要的全部数据"""
    E._reset(model, data)
    for color, dz in lift.items():
        E._lift(model, data, color, dz)
    mujoco.mj_forward(model, data)

    q_keep = data.qpos[:7].copy()
    data.qpos[:7] = look.LOOK_POSE            # 手臂转到身后，别挡镜头
    mujoco.mj_forward(model, data)
    frame = look.shoot(model, data, cam_cfg)
    data.qpos[:7] = q_keep
    mujoco.mj_forward(model, data)

    cam = frame["cam"]
    det = look.detect_verbose(frame["rgb"], frame["depth"], cam)
    gt = {c: np.array(data.xpos[model.body("cube_" + c).id], float) for c in look.HUES}
    Xw_old, Yw_old = cam.plane_grid(look.CUBE_TOP_Z)     # 旧方法的像素→桌面映射
    old = {}
    for c, d in det.items():
        rc = d["rc"]
        old[c] = np.array([Xw_old[rc[:, 0], rc[:, 1]].mean(),
                           Yw_old[rc[:, 0], rc[:, 1]].mean(), E.OLD_Z])
    pts = cam.unproject_image(frame["depth"])            # (H, W, 3) 世界系点云
    return {"rgb": frame["rgb"], "depth": frame["depth"], "cam": cam,
            "det": det, "gt": gt, "old": old, "pts": pts, "info": frame["depth_info"]}


def _workspace_mask(pts):
    """只留工作台附近的点（桌面 + 方块），去掉地面和背景，点云干净好画"""
    return ((pts[..., 0] > 0.16) & (pts[..., 0] < 0.55)
            & (pts[..., 1] > -0.60) & (pts[..., 1] < 0.60)
            & (pts[..., 2] > -0.02) & (pts[..., 2] < 0.32))


def _cloud_colors(rgb, pts):
    """点云着色：方块用自己的颜色，桌面/背景统一成半透明浅灰（棋盘格纹理对判断 3D 没帮助）"""
    rgba = np.ones((len(pts), 4))
    rgba[:, :3] = rgb.reshape(-1, 3) / 255.0
    table = pts[:, 2] < 0.005
    rgba[table, :3] = 0.80
    rgba[table, 3] = 0.50
    return rgba


def draw(fig, axes, cap, title):
    """把一帧结果画进给定 figure 的四个轴里（PNG 与 GIF 共用）"""
    ax_rgb, ax_d, ax_3d, ax_bar = axes
    cam, det, gt, old = cap["cam"], cap["det"], cap["gt"], cap["old"]
    colors = list(look.HUES)
    pts = cap["pts"]
    work = _workspace_mask(pts)

    # 工作区在图像里的包围盒（用来裁剪 (a) 与 (b)，让 6 个方块看得清）
    rr, cc = np.nonzero(work)
    r0, r1 = max(int(rr.min()) - 40, 0), min(int(rr.max()) + 40, work.shape[0])
    c0, c1 = max(int(cc.min()) - 40, 0), min(int(cc.max()) + 40, work.shape[1])

    # ---------- (a) RGB（裁到工作区）+ 检测结果投影回图像 ----------
    ax_rgb.clear()
    ax_rgb.imshow(cap["rgb"][r0:r1, c0:c1], extent=(c0 - 0.5, c1 - 0.5, r1 - 0.5, r0 - 0.5))
    for c in colors:
        if c not in det:
            continue
        u, v, _ = cam.project(np.asarray(det[c]["center"], float))
        ug, vg, _ = cam.project(gt[c])
        ax_rgb.plot([ug], [vg], "x", color="black", ms=11, mew=1.6)
        ax_rgb.plot([u], [v], "o", mfc="none", mec="white", ms=20, mew=3.2)
        ax_rgb.plot([u], [v], "o", mfc="none", mec="black", ms=20, mew=1.2)
    ax_rgb.set_xlim(c0 - 0.5, c1 - 0.5); ax_rgb.set_ylim(r1 - 0.5, r0 - 0.5)
    ax_rgb.set_title("(a) RGB view cropped to workspace + detected 3D centers\n"
                     r"$\circ$ detected (reprojected),  $\times$ ground truth", fontsize=10)
    ax_rgb.set_xticks([]); ax_rgb.set_yticks([])

    # ---------- (b) 世界系高度图（不是相机深度：直接看每个像素离桌面多高） ----------
    ax_d.clear()
    zmap = np.where(work, pts[..., 2], np.nan)
    im = ax_d.imshow(zmap[r0:r1, c0:c1], cmap="turbo", vmin=-0.005, vmax=0.18)
    cb = fig.colorbar(im, ax=ax_d, fraction=0.046, pad=0.03)
    cb.set_label("world z of point (m)", fontsize=8)
    zt = sorted({round(float(gt[c][2] + look.CUBE_HALF), 3) for c in colors})
    ax_d.set_title("(b) height map: z of each pixel in world (m)\n"
                   "table = 0, cube tops = %s" % ", ".join("%.3f" % z for z in zt), fontsize=10)
    ax_d.set_xticks([]); ax_d.set_yticks([])

    # ---------- (c) 3D 点云 ----------
    ax_3d.clear()
    step = 2
    sub = np.zeros_like(work); sub[::step, ::step] = True
    sel = work & sub
    p3 = pts[sel]
    col = _cloud_colors(cap["rgb"][sel], p3)
    ax_3d.scatter(p3[:, 0], p3[:, 1], p3[:, 2], c=col, s=3.5,
                  depthshade=False, linewidths=0)

    for c in colors:
        if c not in det:
            continue
        pn = np.asarray(det[c]["center"], float)
        po = old[c]
        pg = gt[c]
        ax_3d.plot([po[0], pg[0]], [po[1], pg[1]], [po[2], pg[2]],
                   "--", color="black", lw=1.2)
        ax_3d.plot([po[0]], [po[1]], [po[2]], "^", mfc="0.7", mec="black", ms=7, mew=1.0)
        ax_3d.plot([pg[0]], [pg[1]], [pg[2]], "x", color="black", ms=8, mew=2.0)
        ax_3d.plot([pn[0]], [pn[1]], [pn[2]], "o", mfc="white", mec="black", ms=9, mew=1.6)
        if pg[2] > look.CUBE_HALF + 0.03:           # 被抬高的方块标一下高度
            ax_3d.text(pg[0], pg[1] - 0.06, pg[2] + 0.035,
                       "%s z=%.3f" % (c, pg[2] + look.CUBE_HALF),
                       fontsize=7, ha="center", color="black")
    ax_3d.set_title("(c) 3D point cloud, world frame (true scale)\n"
                    r"$\circ$ new (depth unprojection),  $\triangle$ old (flat plane),  $\times$ GT",
                    fontsize=10)
    ax_3d.set_xlim(0.20, 0.48); ax_3d.set_ylim(-0.46, 0.46); ax_3d.set_zlim(-0.01, 0.20)
    ax_3d.set_xlabel("X (m)", fontsize=8); ax_3d.set_ylabel("Y (m)", fontsize=8)
    ax_3d.set_zlabel("Z (m)", fontsize=8)
    ax_3d.tick_params(labelsize=7)
    ax_3d.set_box_aspect((0.28, 0.92, 0.24), zoom=1.5)   # 真实比例（不夸张 z），zoom 只是放大画面
    ax_3d.view_init(elev=30, azim=-62)
    ax_3d.locator_params(axis="z", nbins=4)

    # ---------- (d) 误差柱状图 ----------
    ax_bar.clear()
    x = np.arange(len(colors))
    en = [float(np.linalg.norm(np.asarray(det[c]["center"], float) - gt[c]) * 1000)
          if c in det else 0.0 for c in colors]
    eo = [float(np.linalg.norm(old[c] - gt[c]) * 1000) if c in det else 0.0 for c in colors]
    ax_bar.bar(x - 0.19, en, width=0.38, color="#2b6cb0", label="new: depth unprojection")
    ax_bar.bar(x + 0.19, eo, width=0.38, color="#c05621", label="old: flat plane z=0.044")
    for i, (a, b) in enumerate(zip(en, eo)):
        ax_bar.text(x[i] - 0.19, a, "%.1f" % a, ha="center", va="bottom", fontsize=7, color="#1a365d")
        ax_bar.text(x[i] + 0.19, b, "%.1f" % b, ha="center", va="bottom", fontsize=7, color="#7b341e")
    ax_bar.set_xticks(x); ax_bar.set_xticklabels(colors, fontsize=8)
    ax_bar.set_ylabel("3D error |est - GT| (mm)", fontsize=9)
    ax_bar.set_title("(d) 3D position error per cube (mm)", fontsize=10)
    ax_bar.grid(axis="y", ls=":", alpha=0.5)
    ax_bar.legend(fontsize=8, loc="upper right")
    top = max(max(en), max(eo))
    if top > 0:
        ax_bar.set_ylim(0, top * 1.18 + 0.2)

    info = cap["info"]
    fig.suptitle("%s   |   depth check: scale=%.4f, table residual rms=%.2f mm, ok=%s"
                 % (title, info["scale"], info["z_rms_mm"], info["ok"]),
                 fontsize=12, y=0.985)
    fig.tight_layout(rect=(0, 0, 1, 0.96))


def save_png(cap, path, title):
    fig = plt.figure(figsize=(15, 10.5))
    axes = (fig.add_subplot(2, 2, 1),
            fig.add_subplot(2, 2, 2),
            fig.add_subplot(2, 2, 3, projection="3d"),
            fig.add_subplot(2, 2, 4))
    draw(fig, axes, cap, title)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def save_gif(cap, path, title, frames=24):
    """旋转视角的 GIF：一眼看出这是真 3D（桌面上 6 个方块 + 抬高的两个）"""
    fig = plt.figure(figsize=(7.2, 6.2))
    ax = fig.add_subplot(111, projection="3d")
    pts = cap["pts"]
    m = _workspace_mask(pts)
    sub = np.zeros_like(m); sub[::3, ::3] = True
    sel = m & (sub | (pts[..., 2] >= 0.005))       # 方块点全留，桌面点抽稀
    p3 = pts[sel]
    col = _cloud_colors(cap["rgb"][sel], p3)
    col[np.asarray(pts[sel][:, 2] < 0.005), 3] = 0.75
    det, gt, old = cap["det"], cap["gt"], cap["old"]

    def _frame(i):
        ax.clear()
        ax.scatter(p3[:, 0], p3[:, 1], p3[:, 2], c=col, s=3.0, depthshade=False, linewidths=0)
        for c in look.HUES:
            if c not in det:
                continue
            pn = np.asarray(det[c]["center"], float)
            ax.plot([old[c][0], gt[c][0]], [old[c][1], gt[c][1]], [old[c][2], gt[c][2]], "--",
                    color="black", lw=1.0)
            ax.plot([old[c][0]], [old[c][1]], [old[c][2]], "^", mfc="0.6", mec="black", ms=7)
            ax.plot([pn[0]], [pn[1]], [pn[2]], "o", mfc="white", mec="black", ms=8, mew=1.5)
            ax.plot([gt[c][0]], [gt[c][1]], [gt[c][2]], "x", color="black", ms=7, mew=2)
        ax.set_xlim(0.20, 0.48); ax.set_ylim(-0.46, 0.46); ax.set_zlim(-0.01, 0.20)
        ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)"); ax.set_zlabel("Z (m)")
        ax.set_box_aspect((0.28, 0.92, 0.24), zoom=1.35)
        ax.view_init(elev=30, azim=-62 + 360.0 * i / frames)
        ax.set_title(title, fontsize=9)

    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.10, top=0.90)
    anim = FuncAnimation(fig, _frame, frames=frames, interval=120)
    anim.save(path, writer=PillowWriter(fps=8))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="画出 3D 定位的效果图")
    ap.add_argument("--scene", default="all", help="A / B / C，默认 all")
    ap.add_argument("--gif", action="store_true", help="额外输出旋转 GIF")
    args = ap.parse_args()

    model = mujoco.MjModel.from_xml_path(P.MODEL_PATH)
    data = mujoco.MjData(model)
    os.makedirs(OUT_DIR, exist_ok=True)

    want = list(SCENE_LABEL) if args.scene == "all" else [args.scene.upper()]
    for key in want:
        name, cam_cfg, lift = next(s for s in E.SCENARIOS if s[0].startswith(key))
        cap = capture(model, data, cam_cfg, lift)
        png = os.path.join(OUT_DIR, "look3d_%s.png" % key)
        save_png(cap, png, SCENE_LABEL[key])
        print("已保存 %s" % png)
        if args.gif:
            gif = os.path.join(OUT_DIR, "look3d_%s.gif" % key)
            save_gif(cap, gif, SCENE_LABEL[key])
            print("已保存 %s" % gif)

        # 终端顺手把数字也打出来，方便和 eval_3d.py 对账
        for c in look.HUES:
            if c not in cap["det"]:
                print("  %-7s 未识别" % c)
                continue
            en = np.linalg.norm(np.asarray(cap["det"][c]["center"]) - cap["gt"][c]) * 1000
            eo = np.linalg.norm(cap["old"][c] - cap["gt"][c]) * 1000
            print("  %-7s new %5.1f mm   old %5.1f mm" % (c, en, eo))


if __name__ == "__main__":
    main()
