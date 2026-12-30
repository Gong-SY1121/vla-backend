"""collision_watch.py —— 搬运过程中「擦碰」监测（给 pick_live.py 用，纯逻辑可单测）

监测两类非预期情况（当前搬运目标的方块豁免——抓它、搬它、放它都是正常动作）：
  1. push    : 某块非目标方块单帧位移超过阈值（默认 3mm）→ 被推走 / 碰歪了；
  2. contact : 某块非目标方块的 geom 与夹爪/手臂（link*/hand/*finger）的 geom 接触
               → 擦到了（哪怕这一帧还没推动）。

为什么需要它：整套流程只在开头拍一次照，抓取坐标、落点都基于那一刻的位置；
一旦方块被碰歪，后面就会抓偏/抓空（重试也复用旧坐标）。

用法（pick_live.run_loop 里，设 SIM_WATCH=1 开启）：
    watch = CollisionWatch(model, data)
    watch.observe(phase_name, phase_i, data)   # 每帧调用
    watch.report()                             # 最后打印汇总
"""
import os

import numpy as np

# 默认阈值：单帧位移超过这么多毫米算「被推动」
DEFAULT_PUSH_MM = 3.0


class CollisionWatch:
    def __init__(self, model, data, name_of=None, push_mm=None):
        self.model = model
        self.data = data
        self.push_m = (DEFAULT_PUSH_MM if push_mm is None else float(push_mm)) / 1000.0
        self.name_of = name_of or _default_name_of(model)

        names = {i: (self.name_of(i) or "") for i in range(int(model.nbody))}
        # 方块 body：名字形如 cube_red
        self.cube_body = {}
        for i, n in names.items():
            if n.startswith("cube_"):
                self.cube_body[n[len("cube_"):]] = i
        # 方块 geom → 颜色
        self.cube_geom = {}
        for g in range(int(model.ngeom)):
            if int(model.geom_bodyid[g]) in self.cube_body.values():
                # 反过来查颜色
                for color, bid in self.cube_body.items():
                    if bid == int(model.geom_bodyid[g]):
                        self.cube_geom[g] = color
                        break
        # 手臂/夹爪 geom（link0..link7、hand、左右手指）
        self.arm_geoms = set()
        for g in range(int(model.ngeom)):
            bn = names.get(int(model.geom_bodyid[g]), "")
            if bn == "hand" or bn.endswith("_finger") or bn.startswith("link"):
                self.arm_geoms.add(g)

        self.last_pos = {c: np.asarray(data.xpos[bid], float).copy()
                         for c, bid in self.cube_body.items()}
        self.current_color = None
        self.events = []
        self._seen = set()

    # ---------- 主入口 ----------
    def observe(self, phase_name, phase_i, data):
        """每帧调用：先按阶段名更新「当前目标色」，再查位移与接触。"""
        # 阶段名带颜色（如「伸向 red 上方」）→ 更新当前目标色；
        # 「结束」清空；其余阶段沿用当前任务的目标色。
        if "结束" in phase_name:
            self.current_color = None
        else:
            for c in self.cube_body:
                if c in phase_name:
                    self.current_color = c
                    break

        # 1) 非目标方块被推动
        for color, bid in self.cube_body.items():
            pos = np.asarray(data.xpos[bid], float).copy()
            d = float(np.linalg.norm(pos - self.last_pos[color]))
            self.last_pos[color] = pos
            if d > self.push_m and color != self.current_color:
                self._record("push", phase_name, phase_i, color, d * 1000.0)

        # 2) 非目标方块与手臂/夹爪接触
        ncon = int(getattr(data, "ncon", 0) or 0)
        contact = getattr(data, "contact", None)
        if contact is not None:
            for k in range(ncon):
                try:
                    c = contact[k]
                    g1, g2 = int(c.geom1), int(c.geom2)
                except Exception:
                    continue
                col = self.cube_geom.get(g1)
                arm_g = g2
                if col is None:
                    col = self.cube_geom.get(g2)
                    arm_g = g1
                if col is None or col == self.current_color:
                    continue
                if arm_g in self.arm_geoms:
                    self._record("contact", phase_name, phase_i, col, 0.0)

    # ---------- 记录 / 报告 ----------
    def _record(self, kind, phase_name, phase_i, color, value_mm):
        key = (kind, color, phase_name)
        if key in self._seen:
            return
        self._seen.add(key)
        self.events.append(dict(kind=kind, phase=phase_name, phase_i=int(phase_i),
                                color=color, value_mm=round(float(value_mm), 2)))

    def report(self):
        """打印汇总；返回 True 表示全程没有擦碰。"""
        print("=" * 60)
        if not self.events:
            print("[擦碰监测] 通过：全程没有非目标方块被推动或与夹爪/手臂接触")
            print("=" * 60)
            return True
        print("[擦碰监测] 发现 %d 处擦碰：" % len(self.events))
        for e in self.events:
            if e["kind"] == "push":
                print("  · %-10s 在阶段「%s」被推动 %.1f mm" % (e["color"], e["phase"], e["value_mm"]))
            else:
                print("  · %-10s 在阶段「%s」与夹爪/手臂接触（未计位移）" % (e["color"], e["phase"]))
        print("=" * 60)
        return False


def _default_name_of(model):
    """默认 body 名查询：优先 model.body(i).name，其次 mujoco.mj_id2name
    （没有 mujoco 的 mock 测试可传自定义 name_of）。"""
    try:
        n = model.body(0).name            # 试一下这个接口在当前 mujoco 版本可用
        if isinstance(n, str):
            return lambda i: model.body(int(i)).name or ""
    except Exception:
        pass
    try:
        import mujoco
        return lambda i: mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(i)) or ""
    except Exception:
        return lambda i: ""
