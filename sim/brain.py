"""brain.py —— 机械臂的"大脑"：看图 + 听指令 → 决定搬哪块、搬到哪。

它干三件事：
    1. 用 look.py 拍一张俯视照片，认出六个方块的位置（眼睛）
    2. 把照片和一句中文指令交给"大模型"，模型只做"决定"：
         搬哪几个颜色、每个放到哪里（相对某方块左边/右边/旁边，或者给个像素点）
    3. 我们负责"算数"：把模型的决定换算成桌面上的真实坐标 (x, y)，
       再检查落点有没有压到方块、在不在桌面上（模型说的不一定靠谱，必须校验）

大模型有两条路，配了 Key 就先用云端，没配就退回"规则版"：
    A. 云端 DeepSeek（默认）：设环境变量 DEEPSEEK_API_KEY=sk-xxxx
       复用板块 A 的云端视觉模型（同一个 Key / 同一个 OpenAI 兼容接口）。
    B. 规则版（兜底）：从指令里找颜色词、方位词（左边/右边/旁边），再自己算位置。

想强制用哪条，设环境变量 SIM_BRAIN=cloud / rule；默认 auto（按 A→B 顺序）。

怎么用（在 sim 目录下）：
    python -u brain.py "把紫色方块放到黄色方块左边"     # 单独试一次大脑，看它怎么决定
"""
import io
import os
import re
import json
import math
import base64
import numpy as np
from PIL import Image         # 用来把照片转成 PNG 字节（发给模型要做 base64）

import look                   # 眼睛：拍图 + 像素→桌面坐标 + 认颜色（它内部已处理 egl_patch）
import mujoco                 # look 已经 import 过 mujoco，这里再写一遍只是清楚

# ---------- 送给模型的"题目" ----------
# 注意：模型只做"选择"，不做算术。所以除了像素落点，还允许它用
# {"pick":"purple","side":"left","ref":"yellow"} 这种"放到黄色左边"的写法，
# 距离由我们算（模型不会算，小模型更算不准）。
PROMPT = """你是一台机械臂的大脑。下面这张图是从正上方拍的桌面照片，大小 %d×%d 像素。
像素坐标 (u, v)：u 往右增大，v 往下增大，左上角是 (0,0)。

现在桌上有这些颜色的方块：%s。
（只认这六个英文名：red, yellow, green, cyan, blue, purple）
桌面上画着彩色区域（贴在桌面上的色板，是地方不是方块）：%s

人的指令：%s

这个机械臂会三种动作：
1) 把某个方块整个夹起来，平放到桌面上的空位；
2) 把某个方块夹起来，叠放到另一个本来就在桌面上的方块正上方（只支持叠一层，不会推、不会倒）；
3) 把方块夹起来，放进桌面上的红色或蓝色区域里（区域里会自动把多块方块排开，不用你算位置）。

你不用自己算位置，只回答两件事：
1. pick：要搬哪个颜色的方块（英文颜色名；说"所有方块/全部"时也可以写 "all"，程序会展开成每一块）。
2. 放到哪里，四种写法选一种：
   A. 指令说"放到某个方块的左边/右边/旁边"——用这种：
      {"pick":"purple","side":"left","ref":"yellow"}
      side 只能填 left / right / near，near 表示旁边、附近。
   B. 指令要搬到某个具体位置，或者你想直接指个点——用这种：
      {"pick":"purple","place":[u,v]}
      [u,v] 是图上的像素坐标，要选桌面上空旷、没被方块占着的地方。
   C. 指令说"放到某个方块上面/叠在某个方块上"——用这种：
      {"pick":"red","on":"blue"}
      on 填底下那个方块的英文颜色名，它必须本来就在桌面上、且没有叠在别的东西上面。
   D. 指令说"放到红色区域/蓝色区域/某个区域里"——用这种：
      {"pick":"red","zone":"blue"}
      zone 填区域的颜色（只有 blue / red 两块区域）。说"所有方块/全部"时写 {"pick":"all","zone":"blue"}。

要搬多块就写在 plan 列表里，最多 6 条，格式：
{"plan":[{"pick":"purple","side":"left","ref":"yellow"}]}

例子：
指令"把紫色方块放到黄色方块左边" 回复 {"plan":[{"pick":"purple","side":"left","ref":"yellow"}]}
指令"把红色方块放到蓝色方块上面" 回复 {"plan":[{"pick":"red","on":"blue"}]}
指令"把所有方块放到蓝色区域" 回复 {"plan":[{"pick":"all","zone":"blue"}]}
指令"把红色方块放到蓝色区域" 回复 {"plan":[{"pick":"red","zone":"blue"}]}
指令"把红色方块挪到空的地方" 回复 {"plan":[{"pick":"red","side":"any"}]}
指令"搬走蓝色方块" 回复 {"plan":[{"pick":"blue","side":"any"}]}

注意：
- 说"放到某个方块左边/右边/旁边"是能做到的，用 A 写法回答，不要给空计划。
- 说"放到某个方块上面/叠起来"用 C 写法回答；只允许叠一层，叠放时不要同时把底下那块也写进 plan。
- 说"放到红色区域/蓝色区域"用 D 写法回答：区域是图上的色板，别和同色的方块混淆。
- 只有指令要搬的颜色图上真的没有，或要求叠两层以上/放到不存在的东西上，才回复 {"plan":[]}。
- 只输出一个 JSON 对象，不要输出解释文字，不要用代码块包裹。"""

COLOR_WORDS = {
    "red":    ["红", "red"],
    "yellow": ["黄", "yellow"],
    "green":  ["绿", "green"],
    "cyan":   ["青", "cyan"],
    "blue":   ["蓝", "blue"],
    "purple": ["紫", "purple"],
}

# ---------- 落点的"安全区" ----------
# 桌面上允许放方块的范围（比识别范围稍保守一点，别贴边）
AREA_X = (0.20, 0.44)          # 桌面坐标 x 范围
AREA_Y = (-0.40, 0.40)         # 桌面坐标 y 范围
CLEAR = 0.09                   # 落点离别的方块 / 别的落点至少这么远（米）= 12cm
MAX_TASKS = 6                  # 最多搬几块（六块方块全搬进区域约 1 分钟；原来只有 3）
REL_OFFSET = 0.10              # "放到某方块的左边/右边" 离它多远（米，必须 > CLEAR）

# ---------- 桌角区域（场景里的 zone_red / zone_blue 色板） ----------
# 指令说「放到蓝色区域/红色区域」时，落点不再随机找空位，而是在这块区域里按网格排开。
ZONE_STEP = 0.055              # 区域里相邻两个落点的中心距（方块边长 44mm + 11mm 空隙）
ZONE_EDGE = 0.008              # 方块边缘离区域边界至少留 8mm（区域紧贴桌边时保证方块不会探出桌面）
ALL_PICKS = ("all", "every", "全部", "所有", "全部方块", "所有方块")
# 「XX 区域」：中文「蓝色区域 / 红色区 / 蓝区」，英文 "blue zone / red area"
_ZONE_RE = re.compile(r"(红|蓝|red|blue)\s*色?\s*(?:的)?\s*(?:区域|区|zone|area|box|框)")

# 叠放（把一块放到另一块正上方）：只支持单层，底下方块必须本来就在桌面上。
CUBE_H = 2.0 * look.CUBE_HALF  # 方块高度（米）= 0.044
STACK_CLEAR = 0.004            # 松爪前被搬方块底部离下方方块顶面的余量（米）
GRASP_DZ = 0.008               # 与 pick_live.GRASP_DZ 保持一致：捏合中心比物体中心高 8mm


def stack_drop(ref_center, clearance=STACK_CLEAR):
    """由底下方块中心算出「叠放落点」（= make_phases 里 move 的捏合中心目标）。

    方块中心应停在 ref_center.z + CUBE_H（底面刚好贴住下方顶面）再向上留 clearance，
    而夹爪捏合中心比被夹方块中心高 GRASP_DZ，所以捏合中心目标 =
    ref_center.z + CUBE_H + clearance + GRASP_DZ。
    返回 np.array([x, y, z])（x/y 用底下方块中心，叠在正上方）。
    """
    x, y, z = (float(ref_center[0]), float(ref_center[1]), float(ref_center[2]))
    return np.array([x, y, z + CUBE_H + clearance + GRASP_DZ])

# 照片上的方向 → 桌面坐标该往哪边偏。
# 实测：照片上 u 变大 → x 变大；照片上 v 变大 → y 变小。
# 所以 "照片里的左边" 就是 x 变小， "照片里的上边" 就是 y 变大。
SIDE_DIR = {
    "left":  (-1.0, 0.0),
    "right": (1.0, 0.0),
    "up":    (0.0, 1.0),
    "down":  (0.0, -1.0),
}


# ---------- 桌角区域：解析指令 + 在区域里排落点 ----------
def parse_zone(instruction):
    """找指令里的「XX 区域」说法，返回 (区域颜色, 去掉区域短语后的句子)；没提到区域返回 ("", 原句)。

    支持「蓝色区域 / 蓝色区 / 蓝区 / 红色区域 / red zone / blue area」。
    必须先去掉区域短语：否则「把红色方块放到蓝色区域」里的「蓝」会被当成蓝色方块去搬。
    """
    low = instruction.lower()
    m = _ZONE_RE.search(low)
    if not m:
        return "", instruction
    word = m.group(1)
    color = "blue" if word in ("蓝", "blue") else "red"
    rest = low[:m.start()] + " " + low[m.end():]
    return color, rest


def in_zone(p, zone):
    """点 p（物体中心）的 x/y 是否落在区域矩形里。"""
    x0, x1, y0, y1 = zone["bbox"]
    return (x0 <= float(p[0]) <= x1) and (y0 <= float(p[1]) <= y1)


def zone_slots(zone, step=ZONE_STEP, margin=ZONE_EDGE):
    """在区域里按网格排出所有能完整放下一块方块的中心点，按离区域中心由近到远排序。
    区域太小（放不下一块）返回 []。"""
    cx, cy = zone["center"]
    hx, hy = zone["half"]
    ax, ay = hx - look.CUBE_HALF - margin, hy - look.CUBE_HALF - margin   # 中心能偏多远才不出界
    if ax < -1e-9 or ay < -1e-9:
        return []

    def _axis(a):
        if a < step * 0.5:
            return [0.0]
        n = int(2.0 * a // step) + 1        # +1：两端都放；n 个点等距铺满 2a
        return [float(v) for v in np.linspace(-a, a, n)]

    pts = [(float(cx + dx), float(cy + dy)) for dx in _axis(ax) for dy in _axis(ay)]
    pts.sort(key=lambda p: (p[0] - cx) ** 2 + (p[1] - cy) ** 2)
    return pts


def zones_text(zones):
    """把区域字典写成给模型看的说明文字（也用于终端打印）。"""
    if not zones:
        return "（本场景没有区域）"
    cn = {"red": "红色", "blue": "蓝色"}
    return "、".join("%s 区域（图上的%s色板）" % (c, cn.get(c, c)) for c in zones)


# ================= 1. 看 =================
def see(model, data):
    """拍一张俯视照片并认出方块，返回 (认出的方块坐标, 照片, 像素→x 表, 像素→y 表)。

    方块坐标来自 look.py 的 3D 识别（深度反投影，带真实高度 z）；
    Xw/Yw 是「每个像素打到桌面 z=0 平面的坐标」，只用来把模型给的像素落点
    换算成桌面坐标（平面场合，不需要深度）。
    """
    q = data.qpos[:7].copy()                 # 记下手现在的位置
    data.qpos[:7] = look.LOOK_POSE           # 把手转到身后，别挡镜头
    mujoco.mj_forward(model, data)
    frame = look.shoot(model, data)          # 拍 RGB + 深度
    data.qpos[:7] = q                        # 手放回去
    mujoco.mj_forward(model, data)
    found = look.detect(frame["rgb"], frame["depth"], frame["cam"])
    Xw, Yw = frame["cam"].plane_grid(0.0)    # 桌面顶面 z=0
    return found, frame["rgb"], Xw, Yw


# ================= 2. 问模型 =================
def _api_config():
    key = os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("VLM_API_KEY")
    if not key:
        return None
    base = os.environ.get("VLM_BASE_URL", "https://api.deepseek.com")
    model = os.environ.get("VLM_MODEL", "deepseek-flash")
    return key, base.rstrip("/"), model



def _image_data_uri(img):
    """把 numpy 照片变成一行 data URI（协议里嵌图片用的格式）"""
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _post_json(url, headers, body, timeout):
    """发一个 JSON POST，返回 (状态码, 返回的文字)。没装 requests 也能跑（退回自带库）。"""
    try:
        import requests
        r = requests.post(url, headers=headers, json=body, timeout=timeout)
        return r.status_code, r.text
    except ImportError:
        import urllib.request
        req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"),
                                     headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, r.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read().decode("utf-8", "replace")


def _ask_vlm(img, prompt, timeout=90):
    """把（照片 + 题目）发给视觉模型，返回模型说的那段文字。"""
    key, base, model = _api_config()
    body = {
        "model": model,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": _image_data_uri(img)}},
        ]}],
        "temperature": 0.1,                   # 温度低一点，答案更稳、少胡说
        "max_tokens": 1024,
    }
    if "deepseek" in base:
        body["thinking"] = {"type": "disabled"}   # DeepSeek 默认开思考模式，关掉它更快更省
    code, text = _post_json(base + "/chat/completions",
                            {"Authorization": "Bearer " + key,
                             "Content-Type": "application/json"},
                            body, timeout)
    if code != 200:
        raise RuntimeError("HTTP %d: %s" % (code, text[:300]))
    msg = json.loads(text)["choices"][0]["message"]
    return msg.get("content") or ""        # 有的模型思考模式下 content 可能为空


def _extract_plan(text):
    """从模型回答的那段文字里抠出 JSON 里的 plan 列表。抠不出来返回 None。"""
    i, j = text.find("{"), text.rfind("}")
    if i < 0 or j <= i:
        return None
    try:
        obj = json.loads(text[i:j + 1])
    except Exception as exc:
        print("     回答里的 JSON 解析失败：%s" % exc)
        return None
    plan = obj.get("plan")
    return plan if isinstance(plan, list) else None


# ================= 3. 把模型说的换算、校验 =================
def _push_out(x, y, blockers):
    """如果 (x,y) 离某个障碍物太近，就沿着"远离它"的方向推到刚好 12cm 远。

    返回推好的 (x, y)；推来推去始终不合格就返回 None。
    """
    for _ in range(8):
        moved = False
        for bx, by in blockers:
            dx, dy = x - bx, y - by
            d = math.hypot(dx, dy)
            if d < CLEAR:
                if d < 1e-6:                  # 完全重合：随便挑个方向（往下）
                    dx, dy, d = 0.0, -1.0, 1.0
                x = bx + dx / d * CLEAR
                y = by + dy / d * CLEAR
                moved = True
        x = min(max(x, AREA_X[0]), AREA_X[1])   # 不能推出桌子范围
        y = min(max(y, AREA_Y[0]), AREA_Y[1])
        if not moved:
            break
    ok = all(math.hypot(x - bx, y - by) >= CLEAR - 1e-3 for bx, by in blockers)
    return (x, y) if ok else None


def _free_spot(blockers, near=None):
    """在桌面上按格子找空位：离所有障碍都 ≥ 12cm 的点里，
    没给 near 就返回第一个；给了 near 就返回离 near 最近的那个。"""
    best, best_d = None, 1e9
    for gx in np.arange(0.24, 0.421, 0.04):
        for gy in np.arange(-0.36, 0.361, 0.04):
            x, y = round(float(gx), 3), round(float(gy), 3)
            if all(math.hypot(x - bx, y - by) >= CLEAR for bx, by in blockers):
                if near is None:
                    return x, y
                d = math.hypot(x - near[0], y - near[1])
                if d < best_d:
                    best, best_d = (x, y), d
    return best


def _resolve_spot(x, y, guards):
    """想把落点放在 (x,y)（桌面坐标，米）：
    先关进桌面范围；合格的直接用；不合格就推开一点，还不行就在附近找最近的空位。
    返回 (最终落点 或 None, 是否挪过)。"""
    x = min(max(x, AREA_X[0]), AREA_X[1])
    y = min(max(y, AREA_Y[0]), AREA_Y[1])
    if all(math.hypot(x - bx, y - by) >= CLEAR for bx, by in guards):
        return (x, y), False
    spot = _push_out(x, y, guards)
    if spot is None:
        spot = _free_spot(guards, near=(x, y))
    return spot, True


def to_tasks(plan, found, Xw, Yw, zones=None):
    """把模型的 plan（"放某方块左边" / 像素落点 / 叠在方块上 / 放进桌角区域）
    变成我们程序能用的任务表 [(颜色, 落点), ...]。

    zones：{颜色: {"center", "half", "bbox"}}（look.zones_from_model 的格式），
    只有 plan 里出现 {"zone": ...} 时才用得到。"""
    # 「所有方块」写法：一条 {"pick":"all", ...} 展开成每块各一条
    expanded = []
    for item in plan:
        if isinstance(item, dict) and str(item.get("pick", "")).strip().lower() in ALL_PICKS:
            for c in found:
                sub = dict(item)
                sub["pick"] = c
                expanded.append(sub)
        else:
            expanded.append(item)
    plan = expanded

    H, W = Xw.shape if Xw is not None else (0, 0)
    tasks = []
    used = []
    # 障碍物 = 现在桌上所有方块的位置；之后每个新落点也算障碍，免得两两撞上
    blockers = [(float(p[0]), float(p[1])) for p in found.values()]
    # 区域排落点时，只有「不会被搬走」的方块才算占着位置
    plan_colors = {str(it.get("pick", "")).strip().lower()
                   for it in plan if isinstance(it, dict)}
    stay_blocks = [(float(p[0]), float(p[1])) for c, p in found.items() if c not in plan_colors]
    zone_slots_left = {}        # {区域颜色: 还没用掉的网格落点}

    # 计划里的「叠放底下方块」：不能同时被搬走，且一块只能被叠一次（单层叠放）
    stack_refs = {str(it.get("on") or "").strip().lower()
                  for it in plan if isinstance(it, dict) and it.get("on")}
    stacked_on = []

    for item in plan:
        if len(tasks) >= MAX_TASKS:
            print("   （超过 %d 个任务，后面的不要了）" % MAX_TASKS)
            break
        if not isinstance(item, dict):
            continue
        color = str(item.get("pick", "")).strip().lower()
        if color not in found:
            print("   跳过 %r：照片里没看到这个颜色的方块" % color)
            continue
        if any(c == color for c, _ in tasks):
            print("   跳过 %s：同一块不能搬两次" % color)
            continue
        if color in stack_refs:
            print("   跳过 %s：它是别人要叠上去的底座，不能搬走" % color)
            continue

        # ---- 叠放：直接放到 ref 方块正上方（不经过「离障碍 9cm」的推开逻辑）----
        on = str(item.get("on") or "").strip().lower()
        if on:
            if on == color:
                print("   跳过 %s：不能叠在自己上面" % color)
                continue
            if on not in found:
                print("   跳过 %s：照片里没看到要叠上去的 %s 方块" % (color, on))
                continue
            if on in stacked_on:
                print("   跳过 %s：%s 上已经叠了一块（只支持单层叠放）" % (color, on))
                continue
            if on in [c for c, _ in tasks]:
                print("   跳过 %s：%s 已经被搬走，不能当底座" % (color, on))
                continue
            drop = stack_drop(found[on])
            print("   %-7s → 叠在 %s 上面 (%.3f, %.3f) 高度 z=%.3f %s"
                  % (color, on, drop[0], drop[1], drop[2], item.get("why", "")))
            tasks.append((color, drop))
            stacked_on.append(on)
            used.append((float(drop[0]), float(drop[1])))
            continue

        # ---- 区域：放进桌角色块里（自动按网格排开，不压区域里原有的方块）----
        zone_name = str(item.get("zone") or "").strip().lower()
        if zone_name:
            zone = (zones or {}).get(zone_name)
            if zone is None:
                print("   跳过 %s：场景里没有 %s 区域" % (color, zone_name))
                continue
            if in_zone(found[color], zone):
                print("   跳过 %s：它已经在 %s 区域里了" % (color, zone_name))
                continue
            if zone_name not in zone_slots_left:
                sep = look.CUBE_HALF * 2.0 + 0.004
                zone_slots_left[zone_name] = [
                    s for s in zone_slots(zone)
                    if all(max(abs(s[0] - bx), abs(s[1] - by)) >= sep for bx, by in stay_blocks)]
            slots = zone_slots_left[zone_name]
            if not slots:
                print("   跳过 %s：%s 区域已经放满了" % (color, zone_name))
                continue
            x2, y2 = slots.pop(0)
            print("   %-7s → %s 区域 (%.3f, %.3f) %s"
                  % (color, zone_name, x2, y2, item.get("why", "")))
            tasks.append((color, np.array([x2, y2, 0.022])))
            used.append((x2, y2))
            continue

        guards = blockers + used
        want = None            # 想放的点（桌面坐标，米）
        near_ref = None        # 只想去参照方块旁边找个空位
        where = ""

        if ("side" in item) or ("rel" in item):
            side = str(item.get("side") or item.get("rel") or "").strip().lower()
            ref = str(item.get("ref") or "").strip().lower()
            if side in SIDE_DIR and ref in found:
                dx, dy = SIDE_DIR[side]
                rx, ry = float(found[ref][0]), float(found[ref][1])
                want = (rx + dx * REL_OFFSET, ry + dy * REL_OFFSET)
                where = "（%s 的 %s 侧）" % (ref, side)
            elif ref in found:
                near_ref = (float(found[ref][0]), float(found[ref][1]))
                where = "（%s 旁边）" % ref
            else:
                where = "（任意空位）"
        elif item.get("place") is not None:
            place = item.get("place")
            try:
                u = int(np.clip(round(float(place[0])), 0, W - 1))
                v = int(np.clip(round(float(place[1])), 0, H - 1))
            except Exception:
                print("   跳过 %s：落点格式不对 %r" % (color, place))
                continue
            want = (float(Xw[v, u]), float(Yw[v, u]))
            if not (np.isfinite(want[0]) and np.isfinite(want[1])):
                print("   跳过 %s：落点像素[%d,%d] 不在桌面上" % (color, u, v))
                continue
            where = "（像素[%d,%d]）" % (u, v)
        else:
            where = "（任意空位）"

        if near_ref is not None:
            spot, moved = _free_spot(guards, near=near_ref), False
        elif want is not None:
            spot, moved = _resolve_spot(want[0], want[1], guards)
        else:
            spot, moved = _free_spot(guards), False
        if spot is None:
            print("   %s：找不到不挡道的位置，跳过" % color)
            continue

        x2, y2 = spot
        note = "（原落点不合适，已挪到最近空位）" if moved else ""
        print("   %-7s → 桌面 (%.3f, %.3f) %s %s %s"
              % (color, x2, y2, where, item.get("why", ""), note))
        tasks.append((color, np.array([x2, y2, 0.022])))
        used.append((x2, y2))
    return tasks


# ================= 4. 规则版（没配模型 / 模型没给出结果时用） =================
# 规则版认识的说法：颜色词 + "左边/右边/旁边"（"放到某个方块左边"这种）
SIDE_WORDS = [
    ("左边", "left"), ("左侧", "left"), ("左面", "left"), ("左方", "left"), ("left", "left"),
    ("右边", "right"), ("右侧", "right"), ("右面", "right"), ("右方", "right"), ("right", "right"),
    ("旁边", "near"), ("旁侧", "near"), ("边上", "near"), ("附近", "near"),
    ("挨着", "near"), ("紧挨", "near"), ("near", "near"), ("beside", "near"),
]


def _parse_side(instruction):
    """从指令里找方位词，返回 (方位, 方位词在句子里的下标)；找不到返回 ("", -1)"""
    low = instruction.lower()
    side, at = "", -1
    for w, sd in SIDE_WORDS:
        p = low.find(w)
        if p >= 0 and (at < 0 or p < at):
            side, at = sd, p
    return side, at


# 规则版认识的叠放说法（"把红色放到蓝色上面"这种）
STACK_WORDS = ["上面", "上方", "顶上", "顶部", "上边", "叠在", "叠到", "叠放",
               "堆在", "堆到", "on top", "onto", "above"]


def _parse_stack(instruction):
    """从指令里找叠放词，返回 (词在句中的下标, 用的词)；找不到返回 (-1, "")
    英文 "on top of" 比 "on top" 更精确（下标指到 of 后面）。"""
    low = instruction.lower()
    if "on top of" in low:
        return low.find("on top of") + len("on top of"), "on top of"
    at, word = -1, ""
    for w in STACK_WORDS:
        p = low.find(w)
        if p >= 0 and (at < 0 or p < at):
            at, word = p, w
    return at, word


def _find_ref(hits, at, prefer_after=False):
    """找方位/叠放词 at 的「参照物」：离它最近的颜色词。
    默认先看前面 ≤5 字，没有就往后 ≤8 字（中文"蓝色方块上面"）；
    prefer_after=True 时先看后面（英文"red on top of blue" / "red above blue"）。
    返回 (颜色, 颜色在句中的下标)，找不到返回 ("", -1)。"""
    def _before():
        best = None
        for p, c in hits:
            if 0 <= at - p <= 5 and (best is None or (at - p) < best[0]):
                best = (at - p, c, p)
        return best

    def _after():
        best = None
        for p, c in hits:
            if 0 < p - at <= 8 and (best is None or (p - at) < best[0]):
                best = (p - at, c, p)
        return best

    best = (_after() if prefer_after else _before())
    if best is None:
        best = (_before() if prefer_after else _after())
    return (best[1], best[2]) if best is not None else ("", -1)


def rule_plan(found, instruction, zones=None):
    """规则版大脑：从指令里找颜色词（按出现先后）；
    说了"放到红色/蓝色区域里"就全部放进那块区域（没点颜色＝所有方块）；
    说了"放到某方块左边/右边/旁边"（参照物颜色紧挨着方位词）就放到它旁边；
    说了"放到某方块上面/叠在…上"就叠到它正上方（单层）；
    否则自动找个空位。"""
    # 区域优先：必须在叠放/方位之前判断，否则「蓝色区域」里的「蓝」会被当成蓝色方块
    zone_name, rest = parse_zone(instruction)
    if zone_name:
        if not zones or zone_name not in zones:
            print("   场景里没有 %s 区域，这条指令做不了" % zone_name)
            return []
        zone = zones[zone_name]
        low_rest = rest.strip()
        hits_z = []
        for color, words in COLOR_WORDS.items():
            pos = [low_rest.find(w) for w in words if low_rest.find(w) >= 0]
            if pos and color in found:
                hits_z.append((min(pos), color))
        hits_z.sort()
        if hits_z:
            colors = [c for _, c in hits_z]
        else:
            colors = [c for c in found if not in_zone(found[c], zone)]
        colors = colors[:MAX_TASKS]
        print("   区域任务：%s → %s 区域"
              % ("、".join(colors) if colors else "（没有要搬的）", zone_name))
        return to_tasks([{"pick": c, "zone": zone_name} for c in colors],
                        found, None, None, zones=zones)

    low = instruction.lower()
    hits = []
    for color, words in COLOR_WORDS.items():
        pos = [low.find(w) for w in words if low.find(w) >= 0]
        if pos and color in found:
            hits.append((min(pos), color))
    hits.sort()

    # 叠放优先：指令里有叠放词、且旁边能找到底座方块
    stack_at, stack_word = _parse_stack(instruction)
    if stack_at >= 0:
        # 英文语序是 "red on top of blue"/"red above blue"：底座在后面
        s_ref, s_ref_pos = _find_ref(
            hits, stack_at, prefer_after=stack_word in ("on top of", "onto", "above"))
        if s_ref in found:
            s_colors = [c for p, c in hits if 0 <= p < s_ref_pos] or \
                       [c for _, c in hits if c != s_ref]
            if s_colors:
                color = s_colors[0]
                if len(s_colors) > 1:
                    print("   （规则版只叠一块，先搬 %s，其余忽略）" % color)
                drop = stack_drop(found[s_ref])
                print("   %-7s → 叠在 %s 上面 (%.3f, %.3f) 高度 z=%.3f"
                      % (color, s_ref, drop[0], drop[1], drop[2]))
                return [(color, drop)]

    side, side_at = _parse_side(instruction)

    # 找"参照物"：方位词前面紧挨着的颜色词（中文："黄色方块左边"），
    # 前面没有就往后找（英文语序："purple left of yellow"）
    ref, ref_pos = ("", -1)
    if side and side_at >= 0:
        ref, ref_pos = _find_ref(hits, side_at)

    if ref:
        colors = [c for p, c in hits if 0 <= p < ref_pos] or \
                 [c for _, c in hits if c != ref]
    else:
        colors = [c for _, c in hits]
    if not colors:                        # 一个颜色都没提到：拿图里 y 最小的两块
        colors = sorted(found, key=lambda c: found[c][1])[:2]
    colors = colors[:MAX_TASKS]

    tasks = []
    blockers = [(float(p[0]), float(p[1])) for p in found.values()]
    for color in colors:
        guards = blockers + [(float(t[1][0]), float(t[1][1])) for t in tasks]
        if side in SIDE_DIR and ref in found:
            rx, ry = float(found[ref][0]), float(found[ref][1])
            dx, dy = SIDE_DIR[side]
            spot, _ = _resolve_spot(rx + dx * REL_OFFSET, ry + dy * REL_OFFSET, guards)
        elif side == "near" and ref in found:
            spot = _free_spot(guards, near=(float(found[ref][0]), float(found[ref][1])))
        else:
            spot = _free_spot(guards)
        if spot is None:
            break
        tasks.append((color, np.array([spot[0], spot[1], 0.022])))
    return tasks


# ================= 5. 对外接口：拆成"看"和"想"两步 =================
def look_only(model, data):
    """第 1 步：拍一张俯视照片并认出方块（只要 2~3 秒）。
    成功返回 (found, img, Xw, Yw)；拍照失败时 img=None。"""
    try:
        found, img, Xw, Yw = see(model, data)
    except Exception as exc:
        print("拍照/识别失败（%s），这一轮就按写死的坐标和任务表来" % exc)
        return {}, None, None, None
    if not found:
        print("照片里一个方块都没认出来，按写死的坐标和任务表来")
    return found, img, Xw, Yw


def think(instruction, found, img, Xw, Yw, memory_text="", zones=None):
    """第 2 步：根据照片 + 指令出任务表 → 返回 (任务表, 方案来源)。
    云端大模型调用要几秒，所以单独拆出来：
    pick_live.py 可以先把 MuJoCo 窗口打开，再调这个，等模型时窗口已经看得见。
    memory_text：会话记忆给的简短历史（上一句做什么、搬过哪块），只作上下文，
    方块当前位置一律以本次照片为准。
    zones：桌角区域 {颜色: {"center","half","bbox"}}（look.zones_from_model 读出来），
    指令说「放到蓝色区域」时用来排落点。"""
    if img is None:
        return [], "拍照失败"
    if not found:
        return [], "没认出方块"

    cfg = _api_config()
    mode = os.environ.get("SIM_BRAIN", "auto").strip().lower()   # auto / cloud / rule
    prompt = PROMPT % (img.shape[1], img.shape[0],
                       "、".join(found.keys()), zones_text(zones), instruction)
    if memory_text:
        prompt += "\n\n补充上下文（只作参考，物体当前位置以这张照片为准）：\n" + memory_text
    tasks = []
    source = ""

    # ① 云端 DeepSeek（配了 Key 且没被强制成 rule）
    if cfg and mode in ("auto", "cloud"):
        print("把照片交给云端视觉模型 %s，请它决定…" % cfg[2])
        try:
            text = _ask_vlm(img, prompt)
            print("模型回答：\n   %s" % text.strip().replace("\n", "\n   ")[:600])
            plan = _extract_plan(text)
            if plan is not None:
                print("按模型给的方案换算（这一步是我们在算）：")
                tasks = to_tasks(plan, found, Xw, Yw, zones=zones)
                if tasks:
                    source = "云端视觉模型 " + cfg[2]
            else:
                print("模型的回答里没有能用的 JSON")
        except Exception as exc:
            print("调用云端视觉模型失败：%s" % exc)

    # ③ 规则版兜底：认颜色 + 认方位（左边/右边/旁边 / 区域 / 叠放），自己算距离
    if not tasks:
        print("用规则版大脑：按指令里的颜色、方位（左边/右边/旁边）或区域找位置")
        tasks = rule_plan(found, instruction, zones=zones)
        source = "规则版（认颜色和方位，但不靠大模型）"
    return tasks, source


def make_plan(model, data, instruction, memory_text="", zones=None):
    """看一眼 → 想办法 → 返回 (认出的方块, 照片, 任务表, 方案来自哪里)
    = look_only + think（brain.py 单独跑、或别处调用时用这个就够）"""
    found, img, Xw, Yw = look_only(model, data)
    tasks, source = think(instruction, found, img, Xw, Yw,
                          memory_text=memory_text, zones=zones)
    return found, img, tasks, source


if __name__ == "__main__":
    # 单独试一次大脑：在 sim 目录下执行
    #     python -u brain.py "把紫色方块放到黄色方块左边"
    # 它会拍一张照、交给大模型、把得到的任务表打印出来（不用开窗口、不动机械臂）。
    import sys
    import mujoco as _mj
    ins = " ".join(sys.argv[1:]).strip() or "把红色方块放到蓝色方块旁边"
    _sim_dir = os.path.dirname(os.path.abspath(__file__))
    _model_path = os.path.join(_sim_dir, "assets", "franka_emika_panda", "my_scene.xml")
    _model = _mj.MjModel.from_xml_path(_model_path)
    _data = _mj.MjData(_model)
    _mj.mj_forward(_model, _data)
    _zones = look.zones_from_model(_model)
    if _zones:
        print("桌角区域：%s" % zones_text(_zones))
    found_, img_, tasks_, src_ = make_plan(_model, _data, ins, zones=_zones)
    if img_ is not None:
        _out_dir = os.path.join(os.path.dirname(_sim_dir), "outputs")
        os.makedirs(_out_dir, exist_ok=True)
        _out_path = os.path.join(_out_dir, "look.png")
        Image.fromarray(img_).save(_out_path)
        print("照片已保存 %s" % _out_path)
    print("方案来源：%s" % (src_ or "（没结果）"))
    for c_, d_ in tasks_:
        print("  搬 %-7s → 放到 (%.3f, %.3f)" % (c_, d_[0], d_[1]))
