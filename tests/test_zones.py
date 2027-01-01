"""test_zones.py —— 桌角区域（红色区域 / 蓝色区域）的纯逻辑测试，不需要 MuJoCo。

覆盖：
  1. look.zones_from_model：从 mock 模型里读出 zone_red / zone_blue 的位置与尺寸
  2. brain.zone_slots：区域里按网格排出 6 个落点（都在区域内、互不重叠、离中心近的在前）
  3. brain.parse_zone：「蓝色区域 / 红区 / blue zone」能解析；「蓝色方块」不误判
  4. to_tasks：{"pick":"all","zone":"blue"} 展开 6 块全进蓝区；单块；区域不存在；
     已在区域内跳过；避开区域里不会被搬走的方块
  5. rule_plan：「把所有方块放到蓝色区域」「把蓝色方块放到红色区域」中英文；
     不破坏原有叠放/方位指令
  6. look 的检测高度阈值 ZONE_Z_MAX 比方块顶面低（区域色板不会被当成方块）

运行：python tests/test_zones.py
"""
import os
import sys
import types

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "sim"))
sys.path.insert(0, os.path.join(ROOT, "tests"))

# ---- mock mujoco / egl_patch（look 顶层会 import，但测试里不真正调用渲染）----
if "mujoco" not in sys.modules:
    _mj = types.ModuleType("mujoco")
    _mj.MjModel = object
    _mj.MjData = object
    sys.modules["mujoco"] = _mj
if "egl_patch" not in sys.modules:
    sys.modules["egl_patch"] = types.ModuleType("egl_patch")

import look     # noqa: E402  真实 look（检验 zones_from_model 与阈值）
import brain    # noqa: E402


# 和 my_scene.xml 一致：两块区域占满桌子远端两个角
# 红色在画面左上角（x 小、y 负），蓝色在画面右上角（x 小、y 正）
# 外侧紧贴桌子边框：x=−0.37（远端边）、y=±0.62（左右边）
ZONES = {
    "blue": {"center": (-0.24, 0.48), "half": (0.13, 0.14),
             "bbox": (-0.37, -0.11, 0.34, 0.62)},
    "red":  {"center": (-0.24, -0.48), "half": (0.13, 0.14),
             "bbox": (-0.37, -0.11, -0.62, -0.34)},
}

# 初始 6 块方块都在桌面中间，不在任何区域里
FOUND = {
    "red":    np.array([0.40,  0.00, 0.022]),
    "blue":   np.array([0.35,  0.17, 0.022]),
    "green":  np.array([0.35, -0.17, 0.022]),
    "cyan":   np.array([0.27,  0.17, 0.022]),
    "purple": np.array([0.27, -0.17, 0.022]),
    "yellow": np.array([0.27,  0.00, 0.022]),
}
CUBE_HALF = look.CUBE_HALF


def _in_bbox(x, y, bbox, shrink=0.0):
    x0, x1, y0, y1 = bbox
    return (x0 + shrink - 1e-9 <= x <= x1 - shrink + 1e-9
            and y0 + shrink - 1e-9 <= y <= y1 - shrink + 1e-9)


# ---------- 1. look.zones_from_model ----------
def test_zones_from_model():
    class FakeModel:
        ngeom = 4
        geom_pos = np.array([[0.05, 0.0, -0.02],
                             [-0.24, 0.48, 0.0006],
                             [-0.24, -0.48, 0.0006],
                             [0.10, 0.0, 0.0]])
        geom_size = np.array([[0.42, 0.62, 0.02],
                              [0.13, 0.14, 0.0006],
                              [0.13, 0.14, 0.0006],
                              [0.02, 0.02, 0.02]])

    names = {0: "table_top", 1: "zone_blue", 2: "zone_red", 3: "cube_red"}
    z = look.zones_from_model(FakeModel(), name_of=lambda gid: names.get(gid, ""))
    assert set(z) == {"blue", "red"}, z
    assert np.allclose(z["blue"]["center"], (-0.24, 0.48))
    assert np.allclose(z["blue"]["half"], (0.13, 0.14))
    assert np.allclose(z["blue"]["bbox"], (-0.37, -0.11, 0.34, 0.62))
    assert np.allclose(z["red"]["bbox"], (-0.37, -0.11, -0.62, -0.34))
    # 没有 zone_* 的模型 → 空字典（没有区域的旧场景也能正常跑）
    assert look.zones_from_model(FakeModel(), name_of=lambda gid: "table_top") == {}


def test_zones_inside_look_view_and_work_area():
    """两块区域（含整块色板）必须同时满足：
    ① 在俯视相机 LOOK_CAM 的视野里（不然搬进区域的方块下一句拍不到）；
    ② 在 look 的 3D 工作区 WORK_X/Y 里（不然检测会把它过滤掉）；
    ③ 在桌面范围内（x −0.37~0.47，y ±0.62），色板不悬空。"""
    cam = look.LOOK_CAM
    az, el = np.radians(cam["azimuth"]), np.radians(cam["elevation"])
    fwd = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    pos = np.asarray(cam["lookat"], float) - float(cam["distance"]) * fwd
    right = np.cross(fwd, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    fy = (look.LOOK_H / 2.0) / np.tan(np.radians(45.0) / 2.0)   # fovy=45°，方形像素 fx=fy
    fx = fy
    for color, zone in ZONES.items():
        x0, x1, y0, y1 = zone["bbox"]
        assert -0.37 - 1e-9 <= x0 and x1 <= 0.47 + 1e-9, (color, zone["bbox"])
        assert -0.62 - 1e-9 <= y0 and y1 <= 0.62 + 1e-9, (color, zone["bbox"])
        # 外侧边框要贴着桌子边框：x 远端边 −0.37、y 左右边 ±0.62
        assert abs(x0 - (-0.37)) < 1e-9, (color, x0)
        assert abs((y0 if y0 < 0 else y1) - (0.62 if y0 > 0 else -0.62)) < 1e-9, (color, zone["bbox"])
        assert look.WORK_X[0] <= x0 and x1 <= look.WORK_X[1], (color, look.WORK_X)
        assert look.WORK_Y[0] <= y0 and y1 <= look.WORK_Y[1], (color, look.WORK_Y)
        for x in (x0, x1):
            for y in (y0, y1):
                v = np.array([x, y, 0.0]) - pos
                d = float(np.dot(v, fwd))
                u_px = look.LOOK_W / 2.0 + fx * float(np.dot(v, right)) / d
                v_px = look.LOOK_H / 2.0 - fy * float(np.dot(v, up)) / d
                assert 0.0 <= u_px <= look.LOOK_W, (color, x, y, u_px)
                assert 0.0 <= v_px <= look.LOOK_H, (color, x, y, v_px)


def test_zone_z_filter_threshold():
    # 区域色板顶面 z≈1.2mm，方块顶面 44mm：阈值必须卡在中间，区域才不会当成方块
    assert look.ZONE_Z_MAX < 0.044
    assert look.ZONE_Z_MAX > 0.0012


# ---------- 2. 区域里排落点 ----------
def test_zone_slots_grid():
    slots = brain.zone_slots(ZONES["blue"])
    # 0.26×0.28 的区域，留 8mm 边距后按 0.055m 网格排：4×5 = 20 个落点
    assert len(slots) == 20, len(slots)
    for x, y in slots:
        # 方块整体要落在区域内（中心离边至少 CUBE_HALF），且离桌面边缘留出余量不会探出桌外
        assert _in_bbox(x, y, ZONES["blue"]["bbox"], shrink=CUBE_HALF), (x, y)
        assert x - CUBE_HALF >= -0.37 + brain.ZONE_EDGE - 1e-9, (x, y)
        assert abs(y) + CUBE_HALF <= 0.62 - brain.ZONE_EDGE + 1e-9, (x, y)
    # 两两不重叠（中心距至少 方块边长 + 4mm，按棋盘距离判）
    for i in range(len(slots)):
        for j in range(i + 1, len(slots)):
            dx = abs(slots[i][0] - slots[j][0])
            dy = abs(slots[i][1] - slots[j][1])
            assert max(dx, dy) >= 2 * CUBE_HALF + 0.004 - 1e-9, (slots[i], slots[j])
    # 前 6 个（搬全部 6 块时用到的）都在区域中心附近，不碰最外侧角落
    for x, y in slots[:6]:
        assert abs(x - (-0.24)) <= 0.07 and abs(y - 0.48) <= 0.06, (x, y)
    # 第一个落点应当靠近区域中心
    cx, cy = ZONES["blue"]["center"]
    assert abs(slots[0][0] - cx) < 0.05 and abs(slots[0][1] - cy) < 0.05


def test_zone_slots_too_small():
    # 只放得下一块
    small = {"center": (0.0, 0.0), "half": (0.030, 0.030), "bbox": (-0.03, 0.03, -0.03, 0.03)}
    assert len(brain.zone_slots(small)) == 1
    # 连一块都放不下
    tiny = {"center": (0.0, 0.0), "half": (0.020, 0.020), "bbox": (-0.02, 0.02, -0.02, 0.02)}
    assert brain.zone_slots(tiny) == []


# ---------- 3. 解析「XX 区域」 ----------
def test_parse_zone():
    c, rest = brain.parse_zone("把所有方块放到蓝色区域")
    assert c == "blue" and "所有" in rest and "蓝" not in rest, (c, rest)

    c, rest = brain.parse_zone("把蓝色方块放到红色区域")
    assert c == "red" and "蓝色方块" in rest, (c, rest)

    assert brain.parse_zone("把红色方块放进红区")[0] == "red"
    assert brain.parse_zone("把红色方块放进蓝区")[0] == "blue"
    assert brain.parse_zone("put red cube in blue zone")[0] == "blue"
    assert brain.parse_zone("put it in the red area")[0] == "red"

    # 没有「区域」说法：不能误判成区域
    c, rest = brain.parse_zone("把红色方块放到蓝色方块旁边")
    assert c == "" and rest == "把红色方块放到蓝色方块旁边"
    assert brain.parse_zone("把红色方块放到蓝色方块上面")[0] == ""


# ---------- 4. to_tasks：区域落点 ----------
def test_to_tasks_all_to_blue():
    tasks = brain.to_tasks([{"pick": "all", "zone": "blue"}], FOUND, None, None, zones=ZONES)
    assert len(tasks) == len(FOUND) == 6, tasks
    assert {c for c, _ in tasks} == set(FOUND)
    drops = []
    for c, d in tasks:
        assert _in_bbox(d[0], d[1], ZONES["blue"]["bbox"], shrink=CUBE_HALF), (c, d)
        assert abs(d[2] - 0.022) < 1e-9
        drops.append((float(d[0]), float(d[1])))
    assert len(set(drops)) == 6
    for i in range(6):
        for j in range(i + 1, 6):
            dx = abs(drops[i][0] - drops[j][0])
            dy = abs(drops[i][1] - drops[j][1])
            assert max(dx, dy) >= 2 * CUBE_HALF + 0.004 - 1e-9


def test_to_tasks_zone_single_and_missing():
    t = brain.to_tasks([{"pick": "red", "zone": "red"}], FOUND, None, None, zones=ZONES)
    assert [c for c, _ in t] == ["red"]
    assert _in_bbox(t[0][1][0], t[0][1][1], ZONES["red"]["bbox"], shrink=CUBE_HALF)
    # 区域不存在 / 没传 zones
    assert brain.to_tasks([{"pick": "red", "zone": "green"}], FOUND, None, None, zones=ZONES) == []
    assert brain.to_tasks([{"pick": "red", "zone": "blue"}], FOUND, None, None) == []
    # 传了 Xw/Yw 也照样工作（云端路径会传像素网格）
    t = brain.to_tasks([{"pick": "red", "zone": "blue"}], FOUND,
                       np.zeros((480, 640)), np.zeros((480, 640)), zones=ZONES)
    assert [c for c, _ in t] == ["red"]


def test_to_tasks_zone_skip_inside():
    found2 = dict(FOUND)
    bx, by = ZONES["blue"]["center"]
    found2["green"] = np.array([bx + 0.01, by - 0.01, 0.022])   # 绿块已经在蓝区里
    t = brain.to_tasks([{"pick": "green", "zone": "blue"},
                        {"pick": "red", "zone": "blue"}],
                       found2, None, None, zones=ZONES)
    assert [c for c, _ in t] == ["red"], t


def test_to_tasks_zone_avoids_staying_block():
    # 蓝区中心放着一块不会被搬走的绿块：red 的落点不能压在它上面
    found2 = dict(FOUND)
    bx, by = ZONES["blue"]["center"]
    found2["green"] = np.array([bx, by, 0.022])
    t = brain.to_tasks([{"pick": "red", "zone": "blue"}], found2, None, None, zones=ZONES)
    assert [c for c, _ in t] == ["red"]
    d = t[0][1]
    dx = abs(d[0] - bx)
    dy = abs(d[1] - by)
    assert max(dx, dy) >= 2 * CUBE_HALF + 0.004 - 1e-9, (dx, dy)


def test_to_tasks_zone_capacity():
    # 区域放满（已有 5 块不动，只剩 1 个空位）→ 只搬得进 1 块，其余跳过
    found2 = dict(FOUND)
    sl = brain.zone_slots(ZONES["blue"])
    for c, (x, y) in zip(("green", "cyan", "purple", "yellow", "blue"), sl[1:]):
        found2[c] = np.array([x, y, 0.022])
    t = brain.to_tasks([{"pick": "red", "zone": "blue"}], found2, None, None, zones=ZONES)
    assert [c for c, _ in t] == ["red"]
    assert np.allclose(t[0][1][:2], sl[0], atol=1e-9)
    # 再塞一块进来就放不下了
    t2 = brain.to_tasks([{"pick": "red", "zone": "blue"}, {"pick": "blue", "zone": "blue"}],
                        found2, None, None, zones=ZONES)
    assert [c for c, _ in t2] == ["red"]


# ---------- 5. 规则版：区域指令 ----------
def test_rule_plan_all_to_blue():
    t = brain.rule_plan(FOUND, "把所有方块放到蓝色区域", zones=ZONES)
    assert len(t) == 6, t
    assert all(_in_bbox(d[0], d[1], ZONES["blue"]["bbox"], shrink=CUBE_HALF) for _, d in t)
    t = brain.rule_plan(FOUND, "全部方块都放到蓝色区域里", zones=ZONES)
    assert len(t) == 6
    t = brain.rule_plan(FOUND, "put all cubes in the blue zone", zones=ZONES)
    assert len(t) == 6


def test_rule_plan_color_to_zone():
    t = brain.rule_plan(FOUND, "把红色方块放到蓝色区域", zones=ZONES)
    assert [c for c, _ in t] == ["red"]
    assert _in_bbox(t[0][1][0], t[0][1][1], ZONES["blue"]["bbox"], shrink=CUBE_HALF)

    t = brain.rule_plan(FOUND, "把蓝色方块放到红色区域", zones=ZONES)
    assert [c for c, _ in t] == ["blue"]
    assert _in_bbox(t[0][1][0], t[0][1][1], ZONES["red"]["bbox"], shrink=CUBE_HALF)

    t = brain.rule_plan(FOUND, "把红色和蓝色方块都放到蓝色区域", zones=ZONES)
    assert {c for c, _ in t} == {"red", "blue"}
    for _, d in t:
        assert _in_bbox(d[0], d[1], ZONES["blue"]["bbox"], shrink=CUBE_HALF)


def test_rule_plan_zone_missing():
    assert brain.rule_plan(FOUND, "把所有方块放到蓝色区域", zones=None) == []
    assert brain.rule_plan(FOUND, "把所有方块放到蓝色区域", zones={}) == []


def test_rule_plan_other_instructions_with_zones():
    # 叠放
    t = brain.rule_plan(FOUND, "把红色方块放到蓝色方块上面", zones=ZONES)
    assert [c for c, _ in t] == ["red"]
    assert abs(t[0][1][2] - (0.022 + brain.CUBE_H + brain.STACK_CLEAR)) < 1e-6
    # 方位
    t = brain.rule_plan(FOUND, "把红色方块放到蓝色方块旁边", zones=ZONES)
    assert [c for c, _ in t] == ["red"]
    assert abs(t[0][1][2] - 0.022) < 1e-9
    # 自由空位
    t = brain.rule_plan(FOUND, "把红色方块搬到空的地方", zones=ZONES)
    assert [c for c, _ in t] == ["red"]


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print("共 %d 个用例全部通过" % len(tests))
