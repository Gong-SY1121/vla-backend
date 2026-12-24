"""
label_tool.py —— 给评测图片标真值框

用法：
    1. 把图片放进 eval/images/
    2. python label_tool.py
    3. 浏览器打开 http://127.0.0.1:7861
    4. 在图上点两下：先点目标物体的左上角，再点右下角
    5. 填一句指令（如"找到圆锥"），点保存 → 自动跳到下一张

产出：eval/labels.json，格式
    [{"image": "01.jpg", "prompt": "找到圆锥", "bbox": [x1, y1, x2, y2]}, ...]
"""

import json
import os

import gradio as gr
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
IMAGES = os.path.join(HERE, "images")
LABELS = os.path.join(HERE, "labels.json")

EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

#列出图片目录下的所有图片
def list_images():
    if not os.path.isdir(IMAGES):
        os.makedirs(IMAGES, exist_ok=True)
        return []
    return sorted(f for f in os.listdir(IMAGES) if f.lower().endswith(EXTS))

#加载标签文件
def load_labels():
    if os.path.exists(LABELS):
        with open(LABELS, encoding="utf-8") as f:
            return json.load(f)
    return []

#保存标签文件
def save_labels(items):
    with open(LABELS, "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=2)


names = list_images()
if not names:
    raise SystemExit(f"{IMAGES} 里没有图片，先放几张进去")

state = {"pts": [], "name": names[0]}


def draw_box(img, pts, color=(255, 0, 0), width=4):
    """在图上画出已点击的点 / 已确定的框，方便肉眼确认位置对不对。"""
    if not pts:
        return img

    im = img.copy()
    d = ImageDraw.Draw(im)
    if len(pts) == 1:
        x, y = pts[0]
        r = max(6, width * 2)
        d.ellipse([x - r, y - r, x + r, y + r], outline=color, width=width)
    else:
        x1, y1 = pts[0]
        x2, y2 = pts[-1]
        d.rectangle([min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)],
                    outline=color, width=width)
    return im

#切换到指定图片，并清空已点击的点。
def show(name):
    state["pts"] = []
    state["name"] = name
    img = Image.open(os.path.join(IMAGES, name)).convert("RGB")
    return img, f"{name}  {img.size[0]}×{img.size[1]}   —— 请点左上角，再点右下角"


def on_click(prompt, evt: gr.SelectData):
    name = state["name"]
    img = Image.open(os.path.join(IMAGES, name)).convert("RGB")
    # Gradio 的 Image.select 返回的是原图像素坐标，不是显示坐标
    x, y = int(evt.index[0]), int(evt.index[1])
    if len(state["pts"]) >= 2:
        state["pts"] = []
    state["pts"].append((x, y))

    if len(state["pts"]) == 1:
        tip = f"第一个角 ({x}, {y})，再点对角"
    else:
        x1, y1 = state["pts"][0]
        x3, y3 = state["pts"][1]
        w, h = abs(x3 - x1), abs(y3 - y1)
        tip = (f"框已确定：({min(x1, x3)}, {min(y1, y3)}) - ({max(x1, x3)}, {max(y1, y3)})"
               f"  尺寸 {w}×{h}，填好指令点保存")
    return draw_box(img, state["pts"]), tip


def on_save(prompt):
    if len(state["pts"]) < 2:
        return "还没框完，需要点两下", gr.update()
    x1, y1 = state["pts"][0]
    x3, y3 = state["pts"][1]
    bbox = [min(x1, x3), min(y1, y3), max(x1, x3), max(y1, y3)]
    if bbox[2] - bbox[0] < 20 or bbox[3] - bbox[1] < 20:
        return "框太小了（宽高都要 > 20px），重点两下", gr.update()

    items = [it for it in load_labels() if it["image"] != state["name"]]
    items.append({"image": state["name"], "prompt": prompt or "找到目标物体", "bbox": bbox})
    items.sort(key=lambda it: it["image"])
    save_labels(items)

    idx = names.index(state["name"])
    nxt = names[(idx + 1) % len(names)]
    img, tip = show(nxt)
    return f"已保存 {state['name']} → 共 {len(items)} 条。跳到 {nxt}", img


with gr.Blocks(title="真值标注") as demo:
    gr.Markdown("## 真值标注：点左上角，再点右下角")
    with gr.Row():
        with gr.Column():
            picker = gr.Dropdown(choices=names, value=names[0], label="选择图片")
            canvas = gr.Image(value=show(names[0])[0], label="点两下画框", type="pil")
        with gr.Column():
            prompt_box = gr.Textbox(label="指令", value="找到目标物体")
            tip = gr.Textbox(label="状态", value=show(names[0])[1], lines=3)
            save_btn = gr.Button("保存并跳到下一张", variant="primary")
            done = gr.Textbox(label="已标注", value=f"{len(load_labels())} 条", lines=2)

    picker.change(show, inputs=picker, outputs=[canvas, tip])
    canvas.select(on_click, inputs=prompt_box, outputs=[canvas, tip])
    save_btn.click(on_save, inputs=prompt_box, outputs=[done, canvas])

demo.launch(server_name="127.0.0.1", server_port=7861)
