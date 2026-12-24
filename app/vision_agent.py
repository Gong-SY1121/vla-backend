"""vision_agent.py —— 板块A 的"大脑"封装：图片 + 中文指令 → 抓取坐标 JSON

支持两种后端，用环境变量 VLM_BACKEND 切换（默认 auto：有云端 Key 用云端，否则本地）：
  cloud —— 云端 DeepSeek（或阿里百炼），不占显存、启动快
  local —— 本地 Qwen3-VL-2B-AWQ，不花钱、断网可用，但要吃显存

对外只暴露 VisionAgent(model_path).infer(image_path, prompt) -> str，
返回格式和以前完全一样：
  {"action": "grasp", "x": ..., "y": ...}
  {"action": "none"}
  "PARSE_ERROR:原因" / "图片解析失败: 原因"

云端模式下不会 import torch / transformers，也不会碰显卡。
"""
import base64
import io
import threading
import json

from PIL import Image

from app import config
from app.utils import safe_parse_action_json

# 系统提示词：约束模型只吐 JSON、只给 bbox、允许说 none
SYSTEM_PROMPT = (
    "你是一个机械臂控制中枢。请分析图像，找出目标物体在图中占据的矩形范围，以严格的 JSON 格式输出这个框。"
    "坐标采用相对坐标：x 和 y 的范围都是 0-1000，原点在图像左上角，x 向右增大，y 向下增大。"
    "bbox 的四个数字依次是 [x1, y1, x2, y2]：x1,y1 是框的左上角，x2,y2 是框的右下角。"
    "必须 x1 < x2 且 y1 < y2，框要包住物体的最外缘，不要只框住中心一小块。"
    "如果图中确实没有用户要求的那个物体，不要编造坐标，输出：{\"action\": \"none\"}。"
    "只要图中确实有那个物体，就必须输出它的 bbox，不要输出 none。"
    "有目标时输出：{\"action\": \"grasp\", \"bbox\": [120, 180, 380, 640]}；"
    "没有目标时输出：{\"action\": \"none\"}。不要输出任何其他解释文字！"
    "上面只是格式示意，数字是随便写的，你必须根据图片里物体的实际位置重新判断，不要照抄。"
)

# ---------- 图片加载 ----------
def _load_image(image_path):
    """把三种输入（网址 / base64 data URL / 本地路径）统一读成 RGB 的 PIL 图片。"""
    if image_path.startswith("http"):
        import requests
        response = requests.get(image_path, timeout=10)
        response.raise_for_status()
        return Image.open(io.BytesIO(response.content)).convert("RGB")
    if image_path.startswith("data:image"):
        b64 = image_path.split(",", 1)[1]
        return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
    return Image.open(image_path).convert("RGB")

# ---------- 图片编码 ----------
def _image_data_uri(image):
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

# ---------- 模型加载 ----------
class VisionAgent:

    def __init__(self, model_path=None, backend=None):
        self.backend = (backend or config.VLM_BACKEND).strip().lower()
        if self.backend == "cloud":
            if not config.VLM_API_KEY:
                raise RuntimeError(
                    "VLM_BACKEND=cloud 但没有配置 API Key：请在 .env 里填 "
                    "DEEPSEEK_API_KEY（或 DASHSCOPE_API_KEY），或把 VLM_BACKEND 改成 local"
                )
            self.api_key = config.VLM_API_KEY
            self.base_url = config.VLM_BASE_URL.rstrip("/")
            self.model_name = config.VLM_MODEL
            self.timeout = config.VLM_TIMEOUT
            self.max_tokens = config.VLM_MAX_TOKENS
            print(f">>> 使用云端视觉模型：{self.model_name}（{self.base_url}）")
        else:
            self.backend = "local"
            self._init_local(model_path)

    # ---------- 本地模型 ----------
    def _init_local(self, model_path):
        print(f">>> 正在加载本地模型：{model_path}")
        import torch
        from transformers import AutoProcessor, AutoModelForImageTextToText
        self.processor = AutoProcessor.from_pretrained(model_path)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_path, torch_dtype=torch.float16, device_map="auto"
        )
        print(">>> 本地模型准备就绪！")

    def _infer_local(self, image, prompt, streamer=None):
        processor, model = self.processor, self.model
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]},
        ]
        text = processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = processor(text=[text], images=[image], return_tensors="pt").to("cuda")

        if streamer is not None:
            kwargs = dict(**inputs, streamer=streamer, max_new_tokens=256)
            thread = threading.Thread(target=model.generate, kwargs=kwargs)
            thread.start()
            return thread
        generated_ids = model.generate(**inputs, max_new_tokens=64, do_sample=False)
        output_text = processor.batch_decode(
            generated_ids[:, inputs.input_ids.shape[1]:],
            skip_special_tokens=True,
        )[0]
        return output_text

    # ---------- 云端模型（OpenAI 兼容接口）----------
    def _infer_cloud(self, image, prompt):
        import requests
        body = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": _image_data_uri(image)}},
                ]},
            ],
            "temperature": 0,          # 尽量稳定，方便评测
            "max_tokens": self.max_tokens,
        }
        if "dashscope" in self.base_url:
            body["enable_thinking"] = False
        if "deepseek" in self.base_url:
            body["thinking"] = {"type": "disabled"}   # DeepSeek 默认开思考，关掉更快更省

        try:
            resp = requests.post(
                self.base_url + "/chat/completions",
                headers={"Authorization": "Bearer " + self.api_key,
                         "Content-Type": "application/json"},
                json=body, timeout=self.timeout,
            )
        except Exception as e:
            raise RuntimeError(f"云端视觉模型网络错误: {e}") from e
        if resp.status_code != 200:
            raise RuntimeError(f"云端视觉模型返回 HTTP {resp.status_code}: {resp.text[:300]}")
        try:
            content = resp.json()["choices"][0]["message"].get("content") or ""
        except Exception as e:
            raise RuntimeError(f"云端视觉模型返回格式异常: {resp.text[:300]}") from e
        if not content.strip():
            raise RuntimeError(f"云端视觉模型返回空内容: {resp.text[:300]}")
        return content

    # ---------- 推理入口（对外签名不变）----------
    def infer(self, image_path: str, prompt: str,
              streamer=None) -> str:
        try:
            image = _load_image(image_path)
        except Exception as e:
            return f"图片解析失败: {str(e)}"

        if self.backend == "cloud":
            if streamer is not None:
                raise RuntimeError("云端后端暂不支持流式输出")
            output_text = self._infer_cloud(image, prompt)
        else:
            output_text = self._infer_local(image, prompt, streamer)
            if streamer is not None:
                return output_text

        # 数据清洗：把 AI 废话和 Markdown 标记剔除，只留纯 JSON
        parse_ret = safe_parse_action_json(output_text)
        if parse_ret["ok"]:
            data = parse_ret["data"]
            if data["action"] == "none":                  # 拒识，原样返回
                return json.dumps(data, ensure_ascii=False)
            w, h = image.size                             # 原图的真实宽高
            x1, y1, x2, y2 = data["bbox"]                 # 从框里取四个角
            data["x"] = round((x1 + x2) / 2 / 1000 * w, 1)   # 中心 = 两角平均
            data["y"] = round((y1 + y2) / 2 / 1000 * h, 1)
            data.pop("bbox", None)                        # 摘掉，对外仍只给 x/y
            return json.dumps(data, ensure_ascii=False)
        else:
            return f"PARSE_ERROR:{parse_ret['msg']}"
