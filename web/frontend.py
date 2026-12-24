import gradio as gr
import numpy as np
import matplotlib.pyplot as plt
import requests
import json
import time
from PIL import Image
import io
import base64
from app.config import API_BASE, FRONTEND_HOST, FRONTEND_PORT

# 1. 提交任务给后端
def submit_to_backend(image, prompt):
    if image is None:
        return None, "请先上传图片！"

    # 图片转 Base64
    buffered = io.BytesIO()#
    from PIL import Image
    pil_image = Image.fromarray(image)
    pil_image.save(buffered, format="JPEG")
    img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
    base64_url = f"data:image/jpeg;base64,{img_str}"

    # 发给 FastAPI 的 /submit 接口
    api_url = f"{API_BASE}/api/vision_qa/submit"
    payload = {"image_url": base64_url, "prompt": prompt}

    try:
        print(">>> 前端：已发送任务，等待排队...")
        response = requests.post(api_url, json=payload)
        response.raise_for_status()
        task_id = response.json().get("task_id")
        return task_id
    except Exception as e:
        return f"提交失败: {e}"

# 2. 轮询获取结果并画图
def get_result_and_draw(task_id, image):
    if not task_id or image is None:
        return None, "无效任务或图片"

    api_url = f"{API_BASE}/api/vision_qa/result/{task_id}"

    # 不断轮询，直到 Celery Worker 算完
    for _ in range(60): # 最多等 60 秒
        try:
            response = requests.get(api_url)
            data = response.json()
            print(">>> 后端原始返回:", data)

            if data.get("code") == 200:
                # 解析坐标
                result_json = data["data"]

                # 拒识：模型说图里没有目标 —— 不画点、不报成功
                if result_json.get("action") == "none":
                    return None, "⚠️ 未检测到目标物体，未执行抓取。"

                #解析坐标
                x = result_json.get("x", 0)
                y = result_json.get("y", 0)

                # 画图
                fig, ax = plt.subplots()
                ax.imshow(np.array(image))
                ax.plot(x, y, marker='o', markersize=15, color='red', markerfacecolor='none', markeredgewidth=3)
                ax.plot([x-20, x, x+20], [y-50, y, y-50], color='cyan', linewidth=3)
                ax.axis('off')
                plt.close(fig)

                return fig, f"✅ 抓取成功！机械臂已移动到坐标: (X: {x}, Y: {y})"
            elif data.get("code") == 202:
                time.sleep(1) # 还没算完，等1秒再查
            else:
                return None, f"后端报错: {data}"
        except Exception as e:
            return None, f"轮询失败: {e}"

    return None, (f"⏳ 已等待 {60} 秒，任务仍在后台运行中。\n"
                  f"任务号：{task_id}\n"
                  f"结果不会丢，可稍后再次点击执行，或直接访问 "
                  f"http://127.0.0.1:8000/api/vision_qa/result/{task_id} 查看。")


# 3. 组合两个步骤（因为 Gradio 不好做链式回调，我们在同一个函数里做）
def process_pipeline(image, prompt):
    task_id = submit_to_backend(image, prompt)
    if isinstance(task_id, str) and task_id.startswith("提交失败"):
        return None, task_id
    return get_result_and_draw(task_id, image)


# ---------- 4. MuJoCo 仿真（任务六：网页按钮远程触发仿真）----------
SIM_DEFAULT = "把红色和蓝色的方块搬到桌子上空着的地方，一个放左边一个放右边"

SIM_STATE_NAMES = {
    "running": "运行中", "done": "✅ 搬完了", "closed": "窗口已关闭",
    "failed": "❌ 失败了", "stopped": "⚠️ 已停止", "idle": "空闲",
}


def sim_status_text(s):
    """把后端返回的状态字典排成几行好读的字"""
    state = s.get("state")
    prog = int(round(float(s.get("progress") or 0) * 100))
    lines = ["状态：%s    进度：%d%%" % (SIM_STATE_NAMES.get(state, state), prog),
             "当前阶段：%s" % (s.get("stage") or "—")]
    tasks = s.get("tasks") or []
    if tasks:
        lines.append("任务表：")
        for c, x, y in tasks:
            lines.append("   搬 %-7s → 放到 (%.3f, %.3f)" % (c, x, y))
    if s.get("message"):
        lines.append(s["message"])
    return "\n".join(lines)


def run_sim(instruction):
    """点按钮：让后端启动仿真，然后每 0.5 秒问一次进度，实时刷新到文本框"""
    try:
        r = requests.post(f"{API_BASE}/api/sim/run",
                          json={"instruction": instruction}, timeout=30)
        d = r.json()
    except Exception as e:
        yield "提交失败：%s" % e
        return

    if d.get("code") != 200:
        yield "⚠️ " + d.get("message", "启动失败")
        return

    for _ in range(320):                      # 最多等 160 秒（CPU 推理会比 GPU 慢些）
        try:
            s = requests.get(f"{API_BASE}/api/sim/status", timeout=5).json().get("data", {})
        except Exception as e:
            yield "查询进度失败：%s" % e
            return

        text = sim_status_text(s)
        if s.get("state") in ("done", "stopped"):
            if s.get("alive"):                # 网页触发的仿真不弹窗口；只有手动弹了窗口才提示去拖
                text += "\n\n👉 现在去 MuJoCo 窗口里拖鼠标看看，看完关掉窗口（或点 🛑）"
            yield text
            return
        if s.get("state") in ("closed", "failed"):
            if s.get("state") == "failed" and s.get("log_tail"):
                text += "\n\n--- 日志最后几行 ---\n" + s["log_tail"]
            yield text
            return
        yield text
        time.sleep(0.5)

    yield "⏳ 等了 160 秒还没搬完，看看 data/logs/sim.log 有没有报错，或者点 🛑"


def stop_sim():
    """点"关掉仿真窗口"：让后端把仿真子进程连同窗口一起杀掉"""
    try:
        r = requests.post(f"{API_BASE}/api/sim/stop", timeout=10)
        return r.json().get("message", "已发送关闭指令")
    except Exception as e:
        return "关闭失败：%s" % e


# UI 界面
with gr.Blocks(title="VLA 闭环控制台") as demo:
    gr.Markdown("## 🦾 VLA 工业级视觉抓取控制台")
    gr.Markdown("结合 FastAPI + Redis 队列 + Celery 异步调度，实现真实的前后端分离。")

    with gr.Row():
        with gr.Column():
            image_input = gr.Image(label="实时相机视角")
            text_input = gr.Textbox(label="输入抓取指令", value="找到目标物体并抓取")
            submit_btn = gr.Button("🚀 执行抓取", variant="primary")

        with gr.Column():
            plot_output = gr.Plot(label="机械臂执行画面")
            text_output = gr.Textbox(label="执行日志")

    # ---------- MuJoCo 仿真区（任务六新增）----------
    gr.Markdown("---\n## 🎮 MuJoCo 仿真：网页点一下，仿真里的机械臂自己搬")
    with gr.Row():
        with gr.Column():
            sim_input = gr.Textbox(label="仿真指令（给仿真里的大脑听的话）", value=SIM_DEFAULT)
            with gr.Row():
                sim_run_btn = gr.Button("🤖 在仿真里搬一次", variant="primary")
                sim_stop_btn = gr.Button("🛑 关掉仿真窗口")
        with gr.Column():
            sim_output = gr.Textbox(label="仿真进度", lines=8)

    submit_btn.click(
        fn=process_pipeline,
        inputs=[image_input, text_input],
        outputs=[plot_output, text_output]
    )

    sim_run_btn.click(fn=run_sim, inputs=[sim_input], outputs=[sim_output])
    sim_stop_btn.click(fn=stop_sim, outputs=[sim_output])

if __name__ == "__main__":
    demo.launch(server_name=FRONTEND_HOST, server_port=FRONTEND_PORT)
