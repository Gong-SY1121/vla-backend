"""
tasks.py —— Celery 任务定义

职责：定义"给一张图 + 一句话，返回抓取坐标"这一个异步任务。

两个必须遵守的约束：
1. 本文件会被两个进程 import（Worker 进程、API 进程），
   所以模块顶层**不能**做任何网络 / 模型初始化；VisionAgent 只是轻量的云端客户端，在任务函数里创建（见 async_vision_qa）。
2. 返回值必须严格遵守下面 async_vision_qa 里写的"返回契约"，
   全系统只有这一处定义契约，别的文件都按这个形状取数据。
"""


import json
import logging

from app.celery_app import app
from celery.exceptions import SoftTimeLimitExceeded
from app.vision_agent import VisionAgent


# 用 logging 而不是 print：
# - print 只会打到控制台，且没法区分级别
# - logging 带级别（INFO / ERROR），Worker 日志里能一眼筛出失败
logger = logging.getLogger(__name__)

@app.task(name="tasks.async_vision_qa")
def async_vision_qa(image_path: str, prompt: str) -> dict:
    """异步推理任务。

    返回契约（全系统唯一定义处）：
        成功: {"ok": True,  "error_type": "",            "error": "",   "data": {...}}
        失败: {"ok": False, "error_type": "错误类别",     "error": "原因", "data": None}

    error_type 的取值，方便外部统计失败分布：
        ""            成功
        "parse_error" 模型输出了，但不是合法的坐标 JSON
        "image_error" 图片本身读不了（下载失败、格式损坏）
        （系统级异常不在这里返回，而是 raise 出去，让 Celery 记 FAILURE）
    """

    # ---------- 第一步：调用模型 ----------
    try:
        result = VisionAgent().infer(image_path=image_path, prompt=prompt)

    except SoftTimeLimitExceeded:
        # 软超时：celery_app.py 里配了 task_soft_time_limit=120
        # 这里仍然 raise，让 Celery 把任务标成 FAILURE，而不是假装成功
        logger.error("推理超时（120s），任务被强制中断")
        raise RuntimeError("推理超时（120s）")

    except Exception as e:
        # logger.exception 会自动把完整报错栈打进日志，比 str(e) 信息多得多
        logger.exception("推理过程抛出异常")
        # from e 保留原始错误链，报错栈里能看到"这个错是由哪个错引起的"
        raise RuntimeError(f"推理异常: {e}") from e

    # ---------- 第二步：判断业务结果（任务执行成功了，但结果可能不可用）----------
    if result.startswith("PARSE_ERROR:"):
        # 关键：日志里同时打"指令"和"原始输出"
        # 这两样是后面做失败分析的原材料（能发现哪类指令容易失败）
        logger.error(f"解析失败 | 指令={prompt} | 原始输出={result[:200]}")
        return {"ok": False, "error_type": "parse_error", "error": result, "data": None}

    if result.startswith("图片解析失败"):
        logger.error(f"图片读取失败 | 图片={image_path[:100]} | 详情={result[:200]}")
        return {"ok": False, "error_type": "image_error", "error": result, "data": None}


    # ---------- 第三步：成功，把 JSON 字符串转成 dict 装进信封 ----------
    try:
        data = json.loads(result)
    except json.JSONDecodeError as e:
        # 兜底：正常情况下不会走到这里，但契约要求 data 一定是 dict
        logger.error(f"结果二次解析失败 | 原始={result[:200]} | 错误={e}")
        return {
            "ok": False,
            "error_type": "parse_error",
            "error": f"结果不是合法JSON: {e}",
            "data": None,
        }

    return {"ok": True, "error_type": "", "error": "", "data": data}
