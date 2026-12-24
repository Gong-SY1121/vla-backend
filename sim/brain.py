"""brain.py —— 机械臂的"大脑"：看图 + 听指令 → 决定搬哪块、搬到哪。

它干三件事：
    1. 用 look.py 拍一张俯视照片，认出六个方块的位置（眼睛）
    2. 把照片和一句中文指令交给"大模型"，模型只做"决定"：
         搬哪几个颜色、每个放到哪里（相对某方块左边/右边/旁边，或者给个像素点）
    3. 我们负责"算数"：把模型的决定换算成桌面上的真实坐标 (x, y)，
       再检查落点有没有压到方块、在不在桌面上（模型说的不一定靠谱，必须校验）

大模型有两条路，谁先配好就用谁，都没配就退回"规则版"：
    A. 云端百炼 API（最快）：设环境变量 DASHSCOPE_API_KEY=sk-xxxx
    B. 本地 Qwen3-VL-2B（不花钱、断网可用）：用你原工程那份权重
       ~/wrc/models/qwen3-vl-2b-awq-4bit（也可以用 LOCAL_VLM_PATH 指别的目录）
       它和 vision_agent.py 用的是同一份权重，不需要 Key。
    C. 规则版（兜底）：从指令里找颜色词、方位词（左边/右边/旁边），再自己算位置。

想强制用哪条，设环境变量 SIM_BRAIN=cloud / local / rule；默认 auto（按 A→B→C 顺序）。

怎么用（在 sim 目录下）：
    python -u brain.py "把紫色方块放到黄色方块左边"     # 单独试一次大脑，看它怎么决定
"""
import io
import os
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
# 距离由我们算（模型不会算，2B 这种小模型更算不准）。
PROMPT = """你是一台机械臂的大脑。下面这张图是从正上方拍的桌面照片，大小 %d×%d 像素。
像素坐标 (u, v)：u 往右增大，v 往下增大，左上角是 (0,0)。

现在桌上有这些颜色的方块：%s。
（只认这六个英文名：red, yellow, green, cyan, blue, purple）

人的指令：%s

这个机械臂只会一种动作：把某个方块整个夹起来，平放到桌面上的空位。
它不会叠放（不能放到别的方块上面），不会推、不会倒。

你不用自己算位置，只回答两件事：
1. pick：要搬哪个颜色的方块（英文颜色名）。
2. 放到哪里，两种写法选一种：
   A. 指令说"放到某个方块的左边/右边/旁边"——用这种：
      {"pick":"purple","side":"left","ref":"yellow"}
      side 只能填 left / right / near，near 表示旁边、附近。
   B. 指令要搬到某个具体位置，或者你想直接指个点——用这种：
      {"pick":"purple","place":[u,v]}
      [u,v] 是图上的像素坐标，要选桌面上空旷、没被方块占着的地方。

要搬多块就写在 plan 列表里，最多 3 条，格式：
{"plan":[{"pick":"purple","side":"left","ref":"yellow"}]}

例子：
指令"把紫色方块放到黄色方块左边" 回复 {"plan":[{"pick":"purple","side":"left","ref":"yellow"}]}
指令"把红色方块挪到空的地方" 回复 {"plan":[{"pick":"red","side":"any"}]}
指令"搬走蓝色方块" 回复 {"plan":[{"pick":"blue","side":"any"}]}

注意：
- 说"放到某个方块左边/右边/旁边"是能做到的，用 A 写法回答，不要给空计划。
- 只有指令要搬的颜色图上真的没有，或要求叠放，才回复 {"plan":[]}。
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
MAX_TASKS = 3                  # 最多搬几块（每块 11 秒左右，再多就太久了）
REL_OFFSET = 0.10              # "放到某方块的左边/右边" 离它多远（米，必须 > CLEAR）

# 照片上的方向 → 桌面坐标该往哪边偏。
# 实测：照片上 u 变大 → x 变大；照片上 v 变大 → y 变小。
# 所以 "照片里的左边" 就是 x 变小， "照片里的上边" 就是 y 变大。
SIDE_DIR = {
    "left":  (-1.0, 0.0),
    "right": (1.0, 0.0),
    "up":    (0.0, 1.0),
    "down":  (0.0, -1.0),
}


# ================= 1. 看 =================
def see(model, data):
    """拍一张俯视照片，返回 (认出的方块坐标, 照片, 像素→x 表, 像素→y 表)。

    和 look.look_cubes 做的一样，只是多把 Xw/Yw 两张表留下来——
    后面要把模型给的像素坐标换算成真实坐标，就靠这两张表。
    """
    q = data.qpos[:7].copy()                 # 记下手现在的位置
    data.qpos[:7] = look.LOOK_POSE           # 把手转到身后，别挡镜头
    mujoco.mj_forward(model, data)
    img, cam_args = look.shoot(model, data)  # 拍
    data.qpos[:7] = q                        # 手放回去
    mujoco.mj_forward(model, data)
    Xw, Yw = look.pixel_to_table(model, cam_args)
    found = look.detect(img, Xw, Yw)
    return found, img, Xw, Yw


# ================= 2. 问模型 =================
def _api_config():
    """从环境变量里读"接口地址 / Key / 模型名"。没配 Key 就返回 None。
    支持的 Key 变量（按优先级）：DASHSCOPE_API_KEY（阿里百炼）、DEEPSEEK_API_KEY（DeepSeek）、VLM_API_KEY（通用）。
    VLM_BASE_URL / VLM_MODEL 不填时按 Key 自动选默认值：DeepSeek → deepseek-flash，百炼 → qwen3-vl-plus。"""
    key = (os.environ.get("DASHSCOPE_API_KEY")
           or os.environ.get("DEEPSEEK_API_KEY")
           or os.environ.get("VLM_API_KEY"))
    if not key:
        return None
    if os.environ.get("VLM_BASE_URL"):
        base = os.environ["VLM_BASE_URL"]
    elif os.environ.get("DASHSCOPE_API_KEY"):
        base = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    else:                                 # 只配了 DEEPSEEK_API_KEY（或给了通用 Key）→ 走 DeepSeek
        base = "https://api.deepseek.com"
    if os.environ.get("VLM_MODEL"):
        model = os.environ["VLM_MODEL"]
    else:
        model = "deepseek-flash" if "deepseek" in base else "qwen3-vl-plus"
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
    if "dashscope" in base:
        body["enable_thinking"] = False       # 关掉"深度思考"，只要结论，省时间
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


# ---------- 本地大模型（和 vision_agent.py 同一份权重，不用 Key） ----------
LOCAL_MODEL = os.environ.get(
    "LOCAL_VLM_PATH",
    os.path.expanduser("~/wrc/models/qwen3-vl-2b-awq-4bit"),
)
_local_model = None            # 只加载一次，之后一直复用（放显存里）


def _load_local_model():
    """第一次用到时把本地 Qwen3-VL-2B 加载进显存，之后复用同一个。"""
    global _local_model
    if _local_model is not None:
        return _local_model
    if not os.path.isdir(LOCAL_MODEL):
        raise FileNotFoundError("本地模型目录不存在：%s" % LOCAL_MODEL)
    import torch
    from transformers import AutoProcessor, AutoModelForImageTextToText
    print("   正在加载本地视觉模型 %s（第一次约 10~30 秒）…" % LOCAL_MODEL)
    proc = AutoProcessor.from_pretrained(LOCAL_MODEL)
    model = AutoModelForImageTextToText.from_pretrained(
        LOCAL_MODEL, torch_dtype=torch.float16, device_map="auto"
    )
    _local_model = (proc, model)
    print("   本地模型加载完成")
    return _local_model


def _ask_local(img, prompt, max_new_tokens=256):
    """把（照片 + 题目）交给本地 Qwen3-VL，返回模型说的一段文字。
    和 _ask_vlm 的区别只是：不走网络、不花钱，改用自己显卡上的权重。"""
    import torch
    proc, model = _load_local_model()
    pil = Image.fromarray(img).convert("RGB")
    messages = [
        {"role": "system", "content": "你是一个机械臂规划助手，只输出 JSON。"},
        {"role": "user", "content": [
            {"type": "image"},
            {"type": "text", "text": prompt},
        ]},
    ]
    text = proc.apply_chat_template(messages, add_generation_prompt=True)
    inputs = proc(text=[text], images=[pil], return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return proc.batch_decode(out[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]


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


def to_tasks(plan, found, Xw, Yw):
    """把模型的 plan（"放某方块左边" 或 像素落点）变成我们程序能用的任务表
    [(颜色, 落点), ...]"""
    H, W = Xw.shape
    tasks = []
    used = []
    # 障碍物 = 现在桌上所有方块的位置；之后每个新落点也算障碍，免得两两撞上
    blockers = [(float(p[0]), float(p[1])) for p in found.values()]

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


def rule_plan(found, instruction):
    """规则版大脑：从指令里找颜色词（按出现先后）；
    如果说了"放到某方块左边/右边/旁边"（参照物颜色紧挨着方位词），就真的放到它左边/右边/旁边；
    否则自动找个空位。"""
    low = instruction.lower()
    hits = []
    for color, words in COLOR_WORDS.items():
        pos = [low.find(w) for w in words if low.find(w) >= 0]
        if pos and color in found:
            hits.append((min(pos), color))
    hits.sort()

    side, side_at = _parse_side(instruction)

    # 找"参照物"：方位词前面紧挨着的颜色词（中文："黄色方块左边"），
    # 前面没有就往后找（英文语序："purple left of yellow"）
    ref, ref_pos = "", -1
    if side and side_at >= 0:
        best = None
        for p, c in hits:
            if 0 <= side_at - p <= 5 and (best is None or (side_at - p) < best[0]):
                best = (side_at - p, c, p)
        if best is None:
            for p, c in hits:
                if 0 < p - side_at <= 8 and (best is None or (p - side_at) < best[0]):
                    best = (p - side_at, c, p)
        if best is not None:
            ref, ref_pos = best[1], best[2]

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


def think(instruction, found, img, Xw, Yw):
    """第 2 步：根据照片 + 指令出任务表 → 返回 (任务表, 方案来源)。
    大模型慢（CPU 上 20~40 秒），所以单独拆出来：
    pick_live.py 可以先把 MuJoCo 窗口打开，再调这个，等模型时窗口已经看得见。"""
    if img is None:
        return [], "拍照失败"
    if not found:
        return [], "没认出方块"

    cfg = _api_config()
    mode = os.environ.get("SIM_BRAIN", "auto").strip().lower()   # auto / cloud / local / rule
    prompt = PROMPT % (img.shape[1], img.shape[0],
                       "、".join(found.keys()), instruction)
    tasks = []
    source = ""

    # ① 云端百炼（配了 Key 且没被强制成 rule/local）
    if cfg and mode in ("auto", "cloud"):
        print("把照片交给云端视觉模型 %s，请它决定…" % cfg[2])
        try:
            text = _ask_vlm(img, prompt)
            print("模型回答：\n   %s" % text.strip().replace("\n", "\n   ")[:600])
            plan = _extract_plan(text)
            if plan is not None:
                print("按模型给的方案换算（这一步是我们在算）：")
                tasks = to_tasks(plan, found, Xw, Yw)
                if tasks:
                    source = "云端视觉模型 " + cfg[2]
            else:
                print("模型的回答里没有能用的 JSON")
        except Exception as exc:
            print("调用云端视觉模型失败：%s" % exc)

    # ② 本地 Qwen3-VL-2B（没配 Key、或云端失败时用；不花钱、断网也能用）
    # 网页启动的仿真默认带 SIM_NO_LOCAL_VLM=1：本地模型和 MuJoCo 窗口同进程时，
    # WSL 会在加载权重途中断开整个会话，所以 auto 模式下直接走规则版兜底。
    skip_local = os.environ.get("SIM_NO_LOCAL_VLM") == "1" and mode == "auto"
    if skip_local and not tasks:
        print("跳过本地视觉模型（网页启动仿真时不加载本地大模型，避免把 WSL 带崩），改用规则版")
    if not tasks and mode in ("auto", "local") and not skip_local:
        if os.path.isdir(LOCAL_MODEL):
            print("把照片交给本地视觉模型 Qwen3-VL-2B，请它决定…")
            try:
                text = _ask_local(img, prompt)
                print("模型回答：\n   %s" % text.strip().replace("\n", "\n   ")[:600])
                plan = _extract_plan(text)
                if plan == []:            # 空计划：多半是没看懂"放到左边"，换句直白的话再问
                    print("   模型给了空计划，再直白问一遍…")
                    tip = ("人的指令是「%s」。你只管挑出要搬的颜色，并说放到哪个颜色旁边，"
                           "具体位置由程序算。只输出一个 JSON，例如 "
                           "{\"plan\":[{\"pick\":\"purple\",\"side\":\"left\",\"ref\":\"yellow\"}]}。"
                           % instruction)
                    text = _ask_local(img, tip, max_new_tokens=160)
                    print("模型回答（改问）：\n   %s"
                          % text.strip().replace("\n", "\n   ")[:600])
                    plan = _extract_plan(text)
                if plan is None:
                    # 2B 模型偶尔会先聊天再给 JSON：再提醒一遍，只要 JSON
                    print("   回答里没抠出 JSON，再问一遍（只要 JSON）…")
                    text = _ask_local(img, prompt + "\n\n只输出一个 JSON 对象，不要任何解释文字。",
                                      max_new_tokens=160)
                    print("模型回答（第二次）：\n   %s"
                          % text.strip().replace("\n", "\n   ")[:600])
                    plan = _extract_plan(text)
                if plan is not None:
                    print("按模型给的方案换算（这一步是我们在算）：")
                    tasks = to_tasks(plan, found, Xw, Yw)
                    if tasks:
                        source = "本地视觉模型 qwen3-vl-2b"
                else:
                    print("模型的回答里没有能用的 JSON")
            except Exception as exc:
                print("调用本地视觉模型失败：%s" % exc)
        elif mode == "local":
            print("找不到本地模型目录 %s（可用 LOCAL_VLM_PATH 指定）" % LOCAL_MODEL)

    # ③ 规则版兜底：认颜色 + 认方位（左边/右边/旁边），自己算距离
    if not tasks:
        print("用规则版大脑：按指令里的颜色和方位（左边/右边/旁边）找位置")
        tasks = rule_plan(found, instruction)
        source = "规则版（认颜色和方位，但不靠大模型）"
    return tasks, source


def make_plan(model, data, instruction):
    """看一眼 → 想办法 → 返回 (认出的方块, 照片, 任务表, 方案来自哪里)
    = look_only + think（brain.py 单独跑、或别处调用时用这个就够）"""
    found, img, Xw, Yw = look_only(model, data)
    tasks, source = think(instruction, found, img, Xw, Yw)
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
    found_, img_, tasks_, src_ = make_plan(_model, _data, ins)
    if img_ is not None:
        _out_dir = os.path.join(os.path.dirname(_sim_dir), "outputs")
        os.makedirs(_out_dir, exist_ok=True)
        _out_path = os.path.join(_out_dir, "look.png")
        Image.fromarray(img_).save(_out_path)
        print("照片已保存 %s" % _out_path)
    print("方案来源：%s" % (src_ or "（没结果）"))
    for c_, d_ in tasks_:
        print("  搬 %-7s → 放到 (%.3f, %.3f)" % (c_, d_[0], d_[1]))
