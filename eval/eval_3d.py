"""eval_3d.py —— 3D 定位评测：深度反投影（新）vs 平面假设（旧）

在 WSL 的 vla-backend 环境里跑（需要 MuJoCo 离屏渲染）：
    source sim/scripts/env.sh
    python eval/eval_3d.py
产出：终端表格 + eval/results_3d.csv

三个场景（每个场景 6 个方块全测）：
    A 桌面·俯视   方块都在桌面上，相机 = look.LOOK_CAM（俯视）
    B 抬高·俯视   红色抬高 60mm、蓝色抬高 120mm（模拟叠放 / 不同高度），相机同上
    C 抬高·倾斜   红色 +60mm、蓝色 +120mm，相机换成斜视（elevation=-70°）

两种读法（用同一批顶面像素，只比较"像素+深度 → 3D"这一步）：
    old = 像素射线打到 z=CUBE_TOP_Z 平面、高度写死 0.022（原来的做法）
    new = 像素 + 深度反投影（本次升维）
指标：相对真值方块中心的 dx / dy / dz 与 3D 距离（毫米）。
"""
import csv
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
import look               # noqa: E402
import pick_live as P     # noqa: E402

OUT_CSV = os.path.join(HERE, "results_3d.csv")
OLD_Z = 0.022             # 旧方法写死的方块中心高度

# 斜视相机：从 -y 一侧 20° 偏角俯看桌面（elevation=-70°）
TILT_CAM = dict(lookat=(0.30, 0.0, 0.0), distance=1.30, azimuth=90.0, elevation=-70.0)

SCENARIOS = [
    ("A 桌面·俯视", None, {}),
    ("B 抬高·俯视", None, {"red": 0.06, "blue": 0.12}),
    ("C 抬高·倾斜", TILT_CAM, {"red": 0.06, "blue": 0.12}),
]


def _r2(x):
    """保留 2 位小数，并把 -0.0 归一成 0.0（避免 CSV 里出现 -0.0 的无意义 diff）"""
    return round(float(x), 2) + 0.0


def _reset(model, data):
    """所有物体回到 XML 里的初始状态（机械臂在零位也没关系，拍照时会摆到 LOOK_POSE）"""
    data.qpos[:] = model.qpos0
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)


def _lift(model, data, color, dz):
    """把某颜色的方块整体抬高 dz（改它 free joint 的 z；不跑物理，只影响这一帧渲染）"""
    bid = model.body("cube_" + color).id
    adr = model.jnt_qposadr[model.body_jntadr[bid]]
    data.qpos[adr + 2] += dz


def _measure(model, data, cam_cfg, lift):
    """跑一个场景，返回 (rows, depth_info)"""
    _reset(model, data)
    for color, dz in lift.items():
        _lift(model, data, color, dz)
    mujoco.mj_forward(model, data)

    q_keep = data.qpos[:7].copy()
    data.qpos[:7] = look.LOOK_POSE            # 手臂转到身后，别挡镜头
    mujoco.mj_forward(model, data)
    frame = look.shoot(model, data, cam_cfg)  # 拍 RGB + 深度
    data.qpos[:7] = q_keep
    mujoco.mj_forward(model, data)

    det = look.detect_verbose(frame["rgb"], frame["depth"], frame["cam"])
    Xw_old, Yw_old = frame["cam"].plane_grid(look.CUBE_TOP_Z)   # 旧方法的像素→桌面映射

    rows = []
    for color in look.HUES:
        bid = model.body("cube_" + color).id
        gt = np.array(data.xpos[bid], float)                     # 真值：方块中心
        d = det.get(color)
        if d is None:
            print("   [警告] %s 没认出来" % color)
            rows.append({"color": color, "method": "new", "detected": 0})
            rows.append({"color": color, "method": "old", "detected": 0})
            continue

        new = np.asarray(d["center"], float)
        rc = d["rc"]
        old = np.array([Xw_old[rc[:, 0], rc[:, 1]].mean(),
                        Yw_old[rc[:, 0], rc[:, 1]].mean(), OLD_Z])
        for method, est in (("new", new), ("old", old)):
            e = (est - gt) * 1000.0
            rows.append({"color": color, "method": method, "detected": 1,
                         "dx_mm": _r2(e[0]), "dy_mm": _r2(e[1]),
                         "dz_mm": _r2(e[2]),
                         "err_3d_mm": _r2(np.linalg.norm(e)),
                         "top_z": round(float(d["top_z"]), 4), "n_px": d["n_px"]})
    return rows, frame["depth_info"]


def main():
    model = mujoco.MjModel.from_xml_path(P.MODEL_PATH)
    data = mujoco.MjData(model)

    all_rows = []
    print("=" * 86)
    print("3D 定位评测：old = 打到 z=0.044 平面 + 高度写死 0.022；new = 像素+深度反投影")
    print("=" * 86)
    for name, cam_cfg, lift in SCENARIOS:
        rows, info = _measure(model, data, cam_cfg, lift)
        for r in rows:
            r["scenario"] = name
        all_rows += rows

        print("\n【%s】 深度自检: scale=%.4f  桌面残差 rms=%.2f mm  p95=%.2f mm  "
              "support=%.2f  ok=%s"
              % (name, info["scale"], info["z_rms_mm"], info["z_p95_mm"],
                 info["support"], info["ok"]))
        print("  %-7s %-24s | %-30s | %s" % ("颜色", "真值中心 (x,y,z)", "new: dx   dy   dz  |d| mm",
                                             "old: dx   dy   dz  |d| mm"))
        for color in look.HUES:
            rn = next((r for r in rows if r["color"] == color and r["method"] == "new"), None)
            ro = next((r for r in rows if r["color"] == color and r["method"] == "old"), None)
            if rn is None or not rn.get("detected"):
                print("  %-7s 未识别" % color)
                continue
            gt = np.array(data.xpos[model.body("cube_" + color).id], float)
            # 注意：data 已被下一场景前的 reset 改过吗？没有——本循环里 print 在 _measure 之后，
            # 但 _measure 内部 reset 后 lift 的 qpos 仍保留，xpos 即本场景真值
            print("  %-7s (%6.3f,%6.3f,%6.3f)   | %+5.1f %+5.1f %+5.1f  %5.1f  | %+5.1f %+5.1f %+5.1f  %5.1f"
                  % (color, gt[0], gt[1], gt[2],
                     rn["dx_mm"], rn["dy_mm"], rn["dz_mm"], rn["err_3d_mm"],
                     ro["dx_mm"], ro["dy_mm"], ro["dz_mm"], ro["err_3d_mm"]))

    # ---------- 汇总 ----------
    print("\n" + "=" * 86)
    print("汇总（每场景 6 块的平均 / 最大 3D 误差，毫米）")
    print("  %-14s | %-22s | %-22s | %s" % ("场景", "new 平均 / 最大", "old 平均 / 最大", "new 高度误差 |dz| 平均 / 最大"))
    for name, _, _ in SCENARIOS:
        def _stat(method):
            e = [r["err_3d_mm"] for r in all_rows
                 if r["scenario"] == name and r["method"] == method and r.get("detected")]
            return (float(np.mean(e)), float(np.max(e))) if e else (float("nan"), float("nan"))
        def _dz(method):
            e = [abs(r["dz_mm"]) for r in all_rows
                 if r["scenario"] == name and r["method"] == method and r.get("detected")]
            return (float(np.mean(e)), float(np.max(e))) if e else (float("nan"), float("nan"))
        n_ok = sum(1 for r in all_rows
                   if r["scenario"] == name and r["method"] == "new" and r.get("detected"))
        nm, nx = _stat("new")
        om, ox = _stat("old")
        zm, zx = _dz("new")
        print("  %-14s | %5.1f / %5.1f (%d/6)  | %5.1f / %5.1f        | %5.1f / %5.1f"
              % (name, nm, nx, n_ok, om, ox, zm, zx))

    # ---------- 验收（自动判 PASS/FAIL，退出码 0/1）----------
    # 判据是「new 方法」的硬门槛，任一条不满足就 FAIL：
    #   识别率 6/6、平均 3D 误差 ≤ 5mm、最大 3D 误差 ≤ 10mm、最大 |dz| ≤ 2mm
    print("\n验收（new）：每场景 6/6 识别、平均 3D 误差 ≤ 5mm、最大 ≤ 10mm、最大 |dz| ≤ 2mm")
    all_pass = True
    for name, _, _ in SCENARIOS:
        e = [r["err_3d_mm"] for r in all_rows
             if r["scenario"] == name and r["method"] == "new" and r.get("detected")]
        n_ok = len(e)
        dz_max = max((abs(r["dz_mm"]) for r in all_rows
                      if r["scenario"] == name and r["method"] == "new" and r.get("detected")),
                     default=float("inf"))
        mean_e = float(np.mean(e)) if e else float("inf")
        max_e = float(np.max(e)) if e else float("inf")
        ok = (n_ok == 6 and mean_e <= 5.0 and max_e <= 10.0 and dz_max <= 2.0)
        all_pass = all_pass and ok
        print("  %-14s 识别 %d/6  平均 %5.2f  最大 %5.2f  |dz|max %5.2f  -> %s"
              % (name, n_ok, mean_e, max_e, dz_max, "PASS" if ok else "FAIL"))
    print("总体：%s" % ("PASS" if all_pass else "FAIL"))

    # ---------- 落盘 ----------
    fields = ["scenario", "color", "method", "detected", "dx_mm", "dy_mm", "dz_mm",
              "err_3d_mm", "top_z", "n_px"]
    with open(OUT_CSV, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in all_rows:
            w.writerow({k: r.get(k, "") for k in fields})
    print("\n明细已写入 %s" % OUT_CSV)
    return all_pass


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
