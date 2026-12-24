"""单独测一次 VisionAgent：给一张图 + 一句指令，看模型返回什么。

用法（在项目根目录下）：
    python tests/test_vision_agent.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.vision_agent import VisionAgent

MODEL_PATH = os.getenv("MODEL_PATH", os.path.expanduser("~/wrc/models/qwen3-vl-2b-awq-4bit"))

print("正在加载模型...")
agent = VisionAgent(MODEL_PATH)

# 随便找一张图（用你之前测试成功的本地图或者网图）
image_url = "https://images.unsplash.com/photo-1514888286974-6c03e2ca1dba?q=80&w=600&auto=format&fit=crop"

print("正在让模型提取坐标...")
result = agent.infer(image_path=image_url, prompt="找到图里的猫，输出它的抓取坐标。")

print("\n=== 模型输出的原始结果 ===")
print(result)
