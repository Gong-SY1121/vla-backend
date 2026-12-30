"""vision_agent.py —— 板块A 的"大脑"封装：图片 + 中文指令 → 抓取坐标 JSON

只用一个后端：
  cloud —— 云端 DeepSeek（不占显存、启动快，需要 DEEPSEEK_API_KEY）

对外只暴露 VisionAgent().infer(image_path, prompt) -> str，
返回格式和以前完全一样：
  {"action": "grasp", "x": ..., "y": ...}
  {"action": "none"}
  "PARSE_ERROR:原因" / "图片解析失败: 原因"

云端模式不会 import torch / transformers，也不会碰显卡。
"""
import base64
import io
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

# ---------- 云端模型封装 ----------
class VisionAgent:

    def __init__(self):
        if not config.VLM_API_KEY:
            raise RuntimeError("没有配置 DEEPSEEK_API_KEY：请在项目根目录 .env 里填上 Key")
        self.api_key = config.VLM_API_KEY
        self.base_url = config.VLM_BASE_URL.rstrip("/")
        self.model_name = config.VLM_MODEL
        self.timeout = config.VLM_TIMEOUT
        self.max_tokens = config.VLM_MAX_TOKENS
        print(f">>> 使用云端视觉模型：{self.model_name}（{self.base_url}）")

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

        # DeepSeek 特有处理：默认会开启"思考模式"，这里关掉，更快更省 token
        if "deepseek" in self.base_url:
            body["thinking"] = {"type": "disabled"}

        # 发送 HTTP 请求到云端接口
        try:
            resp = requests.post(
                self.base_url + "/chat/completions",                 # 对话接口路径
                headers={"Authorization": "Bearer " + self.api_key,  # 身份认证
                         "Content-Type": "application/json"},        # 声明请求体是 JSON
                json=body, timeout=self.timeout,                     # body 自动转 JSON；超时由配置决定
            )
        except Exception as e:
            # 网络层错误：断网 / DNS 解析失败 / 连接超时等
            raise RuntimeError(f"云端视觉模型网络错误: {e}") from e

        # 状态码校验：非 200 视为失败，截取前 300 字符方便排查
        if resp.status_code != 200:
            raise RuntimeError(f"云端视觉模型返回 HTTP {resp.status_code}: {resp.text[:300]}")

        # 解析返回内容：逐层取值 choices[0].message.content
        try:
            content = resp.json()["choices"][0]["message"].get("content") or ""
        except Exception as e:
            # 响应不是合法 JSON，或字段结构不符合预期
            raise RuntimeError(f"云端视觉模型返回格式异常: {resp.text[:300]}") from e

        # 内容非空校验：模型可能返回空串
        if not content.strip():
            raise RuntimeError(f"云端视觉模型返回空内容: {resp.text[:300]}")

        # 全部检查通过，返回模型正文（预期是一段 JSON 字符串）
        return content

    # ---------- 推理入口（对外签名不变）----------
    def infer(self, image_path: str, prompt: str) -> str:

        try:
            image = _load_image(image_path)
        except Exception as e:
            return f"图片解析失败: {str(e)}"

        output_text = self._infer_cloud(image, prompt)

        # 数据清洗：把 AI 废话和 Markdown 标记剔除，只留纯 JSON
        parse_ret = safe_parse_action_json(output_text)
        if parse_ret["ok"]:
            data = parse_ret["data"]
            if data["action"] == "none":                  # 拒识，原样返回
                return json.dumps(data, ensure_ascii=False)
            w, h = image.size
            x1, y1, x2, y2 = data["bbox"]
            data["x"] = round((x1 + x2) / 2 / 1000 * w, 1)
            data["y"] = round((y1 + y2) / 2 / 1000 * h, 1)
            data.pop("bbox", None)
            return json.dumps(data, ensure_ascii=False)
        else:
            return f"PARSE_ERROR:{parse_ret['msg']}"
