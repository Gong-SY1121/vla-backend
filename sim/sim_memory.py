"""sim_memory.py —— 机械臂的会话记忆（纯 Python，不依赖 numpy / mujoco，可单测）。

记三样东西：
  1. history      最近做过的指令（最多 MAX_HISTORY 条）：原文、来源、搬了哪些方块、落点、是否成功
  2. positions    上一次拍照看到的各方块 3D 中心（只是辅助，真正抓取前总会重新拍照刷新）
  3. last_moved   上一句实际搬动的最后一个方块（用来理解「把它再搬到…」里的「它」）

持久化到 data/logs/sim_memory.json（被 .gitignore 忽略，不进仓库）：
  关掉重开程序也能看到上一句做了啥，给大脑当上下文；但**不会**拿旧位置当当前坐标，
  每一句开始都重新拍照片、用本次检测结果覆盖。

用法：
    mem = SessionMemory(path)
    mem.update_positions(found)                 # 拍照后刷新位置
    instruction = mem.resolve(instruction)      # 「把它…」→「把红色…」
    context = mem.context()                     # 给云端模型的文字摘要
    mem.record(instruction, source, tasks)      # 一句做完后写入历史
    queue = split_instructions(argv)            # 把命令行参数拆成多句
"""
import os
import re
import json
import time

COLORS = ("red", "yellow", "green", "cyan", "blue", "purple")
COLOR_CN = {
    "red": "红色", "yellow": "黄色", "green": "绿色",
    "cyan": "青色", "blue": "蓝色", "purple": "紫色",
}
COLOR_WORDS = {
    "red": ("红", "red"), "yellow": ("黄", "yellow"), "green": ("绿", "green"),
    "cyan": ("青", "cyan"), "blue": ("蓝", "blue"), "purple": ("紫", "purple"),
}
PRONOUNS = ("刚才那个", "刚才那块", "刚刚那个", "那个方块", "这个方块", "它")
MAX_HISTORY = 12
MAX_TURNS_IN_CONTEXT = 2


def split_instructions(argv):
    """把命令行参数拆成指令队列（每句一条指令）。
    - 多个参数：每个参数各算一句（里面再按 ；; 换行 细分）
    - 单个参数：按 ；; 换行 拆开（不支持英文逗号——指令里可能本来就有逗号）
    - 空白参数丢弃
    """
    chunks = list(argv or [])
    if len(chunks) > 1:
        parts = []
        for c in chunks:
            parts.extend(re.split(r"[；;\n\r]+", str(c)))
    elif len(chunks) == 1:
        parts = re.split(r"[；;\n\r]+", str(chunks[0]))
    else:
        parts = []
    return [p.strip() for p in parts if p.strip()]


class SessionMemory:
    """会话记忆：历史指令 + 位置缓存 + 上一句搬过的方块。"""

    def __init__(self, path=None):
        self.path = path
        self.positions = {}        # color -> [x, y, z]（上一次拍照看到的）
        self.history = []          # 最近若干条指令记录
        self.last_moved = ""       # 上一句最后搬动的方块颜色
        self.last_instruction = ""
        self._load()

    # ---------- 持久化 ----------
    def _load(self):
        if not self.path or not os.path.exists(self.path):
            return
        try:
            with open(self.path, encoding="utf-8") as f:
                data = json.load(f)
            pos = data.get("positions") or {}
            self.positions = {str(k): [float(x) for x in v][:3]
                              for k, v in pos.items()}
            self.history = list(data.get("history") or [])[-MAX_HISTORY:]
            self.last_moved = str(data.get("last_moved") or "")
            self.last_instruction = str(data.get("last_instruction") or "")
        except Exception:
            # 记忆文件坏了不能影响干活：当作空的
            self.positions, self.history = {}, []
            self.last_moved, self.last_instruction = "", ""

    def to_dict(self):
        return {
            "positions": self.positions,
            "history": self.history,
            "last_moved": self.last_moved,
            "last_instruction": self.last_instruction,
        }

    def save(self):
        if not self.path:
            return
        try:
            d = os.path.dirname(self.path)
            if d:
                os.makedirs(d, exist_ok=True)
            tmp = self.path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self.to_dict(), f, ensure_ascii=False, indent=1)
            os.replace(tmp, self.path)
        except Exception:
            pass

    # ---------- 更新 ----------
    def update_positions(self, found):
        """拍照识别后刷新「上次看到的位置」。found: {color: [x,y,z]}"""
        changed = False
        for c, p in (found or {}).items():
            try:
                vals = [round(float(v), 4) for v in list(p)[:3]]
                if len(vals) == 3:
                    self.positions[str(c)] = vals
                    changed = True
            except Exception:
                continue
        if changed:
            self.save()

    def record(self, instruction, source, tasks, aborted=False, note=""):
        """记一句已完成的指令。tasks: [(color, drop_xyz), ...]；返回写入的那条记录。"""
        moved = [c for c, _ in (tasks or [])]
        entry = {
            "n": len(self.history) + 1,
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "instruction": str(instruction),
            "source": str(source or ""),
            "moved": moved,
            "ok": not aborted,
            "tasks": [[c, round(float(d[0]), 3), round(float(d[1]), 3), round(float(d[2]), 3)]
                      for c, d in (tasks or [])],
        }
        if note:
            entry["note"] = note
        self.history.append(entry)
        self.history = self.history[-MAX_HISTORY:]
        self.last_instruction = str(instruction)
        if moved:
            self.last_moved = moved[-1]
        try:
            for c, d in (tasks or []):
                self.positions[c] = [round(float(d[0]), 4),
                                     round(float(d[1]), 4),
                                     round(float(d[2]), 4)]
        except Exception:
            pass
        self.save()
        return entry

    # ---------- 理解指令 / 给模型的上下文 ----------
    def _has_color_word(self, text):
        low = str(text).lower()
        return any(w in low for c in COLORS for w in COLOR_WORDS[c])

    def resolve(self, instruction):
        """把「它 / 刚才那块」替换成上一句搬过的方块颜色；没有记忆、
        或句中已经明确说了颜色时不改。返回处理后的指令字符串。"""
        if not instruction or not self.last_moved:
            return instruction
        out = str(instruction)
        hit = False
        cn = COLOR_CN.get(self.last_moved, self.last_moved)
        for pro in PRONOUNS:
            if pro in out:
                out = out.replace(pro, cn)
                hit = True
        if re.search(r"\bit\b", out, flags=re.IGNORECASE):
            out = re.sub(r"\bit\b", self.last_moved, out, flags=re.IGNORECASE)
            hit = True
        return out if hit else instruction

    def context(self, max_turns=MAX_TURNS_IN_CONTEXT):
        """给云端大脑看的简短历史摘要（纯文本）；没有历史返回空串。"""
        if not self.history:
            return ""
        lines = ["【历史记录（只帮你理解“它/刚才那块”指什么；方块当前位置一律以本次照片为准）】"]
        for h in self.history[-max_turns:]:
            tasks = h.get("tasks") or []
            if tasks:
                where = "；".join("%s → (%.3f, %.3f)" % (t[0], t[1], t[2]) for t in tasks)
            else:
                where = "（没有可执行任务）"
            flag = "" if h.get("ok", True) else "（未成功）"
            lines.append("- 「%s」→ %s%s" % (h.get("instruction", ""), where, flag))
        if self.last_moved:
            lines.append("- 上一句搬过的方块：%s" % self.last_moved)
        return "\n".join(lines)
