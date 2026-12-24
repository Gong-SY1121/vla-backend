"""
eval.py —— VLA 抓取系统的评测基线

作用：拿一批带真值的图片，跑一遍模型，算出"命中率、中心偏差、耗时、幻觉"。
用途：每次改 prompt / 换模型 / 调参数后跑一遍，用数字判断是变好还是变坏。

用法：
    python eval.py                     # 正常评测（需要显卡，直接加载模型）
    python eval.py --repeat 3          # 每张图跑 3 次，额外给出稳定性
    python eval.py --mock              # 不加载模型，用假坐标验证脚本本身
    python eval.py --limit 3           # 只测前 3 张，先试水

目录约定：
    eval/
      images/      图片放这里
      labels.json  真值
      results.csv  跑完自动生成

labels.json 两种写法：
    1) 图里有目标 —— 必须给 bbox（左上、右下两个角）
       {"image": "01_cone.jpg", "prompt": "找到圆锥", "bbox": [1250, 300, 1750, 980]}
    2) 图里没有目标 —— 不写 bbox，写 "expect": "none"
       {"image": "12_no_cup.jpg", "prompt": "找到杯子", "expect": "none"}
       判定：模型只要给出坐标，就算幻觉（当前模型没有"拒绝"这个选项）
"""

import argparse
import csv
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
IMAGES = os.path.join(HERE, "images")
LABELS = os.path.join(HERE, "labels.json")
RESULTS = os.path.join(HERE, "results.csv")

# 把项目根目录塞进模块搜索路径，否则 from app.vision_agent import ... 会失败。
# 原因：python eval/eval.py 时，sys.path[0] 是 eval/ 而不是项目根目录。
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# 模型路径：优先读环境变量，和 tasks.py 的默认值保持一致
MODEL_PATH = os.getenv("MODEL_PATH", os.path.expanduser("~/wrc/models/qwen3-vl-2b-awq-4bit"))

#读取真值标注文件
def load_labels(limit=None):
    if not os.path.exists(LABELS):
        print(f"找不到 {LABELS}")
        print("先跑 python label_tool.py 标注几张图")
        sys.exit(1)
    # utf-8-sig 能同时读带 BOM 和不带 BOM 的文件（记事本另存过会加 BOM）
    with open(LABELS, encoding="utf-8-sig") as f:
        items = json.load(f)
    return items[:limit] if limit else items

#判断模型预测的坐标点有没有落在真值框（bbox）里
def in_bbox(x, y, bbox):
    """预测点是否落在真值框内。这是命中率的唯一判据。"""
    x1, y1, x2, y2 = bbox
    return x1 <= x <= x2 and y1 <= y <= y2

#计算预测点到真值框中心的距离
def center_dist(x, y, bbox):
    """预测点到真值框中心的距离（像素）。衡量'差多少'，不参与命中判定。"""
    x1, y1, x2, y2 = bbox
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    return ((x - cx) ** 2 + (y - cy) ** 2) ** 0.5

#调用一次模型做推理，并把返回结果解析成坐标。
def predict(agent, img_path, prompt):
    """调一次模型。返回 (x, y, 原始输出)；模型答非所问时抛异常。"""
    raw = agent.infer(image_path=img_path, prompt=prompt)
    if raw.startswith("PARSE_ERROR:"):
        raise ValueError(raw)
    if raw.startswith("图片解析失败"):
        raise ValueError(raw)
    data = json.loads(raw)
    if data.get("action") == "none":
        return None, None, raw
    return data["x"], data["y"], raw


def mock_predict(bbox, rep):
    """--mock 模式：在真值框中心附近造一个点，用来验证统计逻辑本身。"""
    offset = (rep * 173) % 400 - 200          # 有的偏里、有的偏外
    if not bbox:                               # 无目标样本：假装模型硬给了一个点
        return 512.0 + offset, 512.0, "MOCK"
    x1, y1, x2, y2 = bbox
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    return round(cx + offset, 1), round(cy + offset * 0.4, 1), "MOCK"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true", help="不加载模型，用假数据验证脚本")
    ap.add_argument("--repeat", type=int, default=1, help="每张图重复几次，默认 1")
    ap.add_argument("--limit", type=int, default=None, help="只测前 N 张")
    args = ap.parse_args()

    items = load_labels(args.limit)
    if not items:
        print("labels.json 里没有样本")
        sys.exit(1)

    agent = None
    if not args.mock:
        from app.vision_agent import VisionAgent
        from app import config
        if config.VLM_BACKEND == "cloud":
            print(f"使用云端视觉模型：{config.VLM_MODEL}（{config.VLM_BASE_URL}）")
        else:
            print(f"加载本地模型：{MODEL_PATH}")
        agent = VisionAgent(MODEL_PATH)

    print(f"\n开始评测：{len(items)} 张图 × {args.repeat} 次\n" + "-" * 66)

    rows = []
    for idx, it in enumerate(items, 1):
        img_path = os.path.join(IMAGES, it["image"])
        bbox = it.get("bbox")
        has_target = bool(bbox)
        # 读图片真实尺寸，用来判断预测点是不是总往画面中心跑
        try:
            from PIL import Image
            with Image.open(img_path) as _im:
                img_w, img_h = _im.size
        except Exception:
            img_w, img_h = 0, 0

        for rep in range(args.repeat):
            t0 = time.time()
            status = "ok"
            try:
                if args.mock:
                    x, y, raw = mock_predict(bbox, rep)
                else:
                    x, y, raw = predict(agent, img_path, it["prompt"])
            except Exception as e:
                x = y = ""
                raw = str(e)[:150]
                status = "fail"
            if status == "ok" and x is None:        # 模型答了 none
                status = "none"
            cost = round(time.time() - t0, 2)

            hit = in_bbox(x, y, bbox) if (status == "ok" and has_target) else False
            dist = round(center_dist(x, y, bbox), 1) if (status == "ok" and has_target) else ""

            rows.append({
                "image": it["image"],
                "prompt": it["prompt"],
                "has_target": int(has_target),
                "rep": rep + 1,
                "pred_x": x,
                "pred_y": y,
                "img_w": img_w,
                "img_h": img_h,
                "hit": int(hit),
                "dist_px": dist,
                "cost_s": cost,
                "status": status,
                "raw": raw,
            })
            if not has_target:
                if status == "ok":
                    mark = "幻觉"
                elif status == "none":
                    mark = "拒识"
                else:
                    mark = "FAIL"
            else:
                if hit:
                    mark = "OK  "
                elif status == "none":
                    mark = "误拒"
                elif status == "fail":
                    mark = "FAIL"
                else:
                    mark = "MISS"
            print(f"[{mark}] {idx:02d}-{rep + 1} {it['image'][:22]:24s} "
                          f"({x}, {y}) 偏差 {dist}  {cost}s")



# ---------- 汇总 ----------
    target_rows = [r for r in rows if r["has_target"]]
    none_rows = [r for r in rows if not r["has_target"]]
    total = len(rows)
    fails = sum(1 for r in rows if r["status"] == "fail")
    costs = [r["cost_s"] for r in rows]

    print("-" * 66)
    print(f"总样本       {len(items)} 张 × {args.repeat} 次 = {total} 条")


    if target_rows:
        n = len(target_rows)
        hits = sum(r["hit"] for r in target_rows)
        dists = [r["dist_px"] for r in target_rows if r["dist_px"] != ""]

        if target_rows:
            n = len(target_rows)
            hits = sum(r["hit"] for r in target_rows)
            dists = [r["dist_px"] for r in target_rows if r["dist_px"] != ""]
            refused = sum(1 for r in target_rows if r["status"] == "none")      # ← 加这行
        print(f"有目标样本   {n} 条")
        print(f"  误拒       {refused}/{n} = {refused / n * 100:5.1f}%   （图里有目标，模型却说没有）")   # ← 加这行
        print(f"  框内命中   {hits}/{n} = ...")     # ↓ 原有的不动

        if dists:
            exact = sum(1 for d in dists if d < 100)
            good = sum(1 for d in dists if d < 200)
            print(f"  精确命中   {exact}/{n} = {exact / n * 100:5.1f}%   偏差 < 100px")
            print(f"  合格命中   {good}/{n} = {good / n * 100:5.1f}%   偏差 < 200px")
            print(f"  平均偏差   {statistics.mean(dists):.0f} px"
                  f"（中位数 {statistics.median(dists):.0f} px）")
        # 模型是不是不论图里物体在哪都往画面中心指
        centered = 0
        for r in target_rows:
            if r["status"] == "ok" and r["img_w"]:
                dx = r["pred_x"] - r["img_w"] / 2.0
                dy = r["pred_y"] - r["img_h"] / 2.0
                if (dx * dx + dy * dy) ** 0.5 < 150:
                    centered += 1
        print(f"  中心化率   {centered}/{n} = {centered / n * 100:5.1f}%   预测点落在画面中心 150px 内")

    if none_rows:
        m = len(none_rows)
        rejected = sum(1 for r in none_rows if r["status"] == "none")
        halluc = sum(1 for r in none_rows if r["status"] == "ok")
        print(f"无目标样本   {m} 条")
        print(f"  正确拒识   {rejected}/{m} = {rejected / m * 100:5.1f}%   （模型说没找到）")
        print(f"  幻觉       {halluc}/{m}   （硬给坐标）")


    print(f"解析失败     {fails}/{total} = {fails / total * 100:.1f}%")
    print(f"平均耗时     {statistics.mean(costs):.2f}s"
          f"（最快 {min(costs):.2f}s / 最慢 {max(costs):.2f}s）")

    # ---------- 稳定性：同一张图多次结果是否一致 ----------
    if args.repeat > 1:
        print("\n稳定性（同一张图多次的坐标标准差，越小越稳）：")
        by_image = {}
        for r in target_rows:
            if r["status"] == "ok":
                by_image.setdefault(r["image"], []).append((r["pred_x"], r["pred_y"]))
        unstable = 0
        for name, pts in by_image.items():
            if len(pts) < 2:
                continue
            sx = statistics.pstdev([p[0] for p in pts])
            sy = statistics.pstdev([p[1] for p in pts])
            flag = "  <-- 抖动大" if max(sx, sy) >= 20 else ""
            if max(sx, sy) >= 20:
                unstable += 1
            print(f"  {name[:26]:28s} σx={sx:6.1f}  σy={sy:6.1f}{flag}")
        print(f"抖动大的图：{unstable} 张（σ > 20px）。有抖动说明采样没关或模型在猜。")

    # ---------- 落盘 ----------
    with open(RESULTS, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n明细已写入 {RESULTS}")


if __name__ == "__main__":
    main()
