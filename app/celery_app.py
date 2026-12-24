from celery import Celery
import os

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")

app = Celery("vla_tasks", broker=REDIS_URL, backend=REDIS_URL)

app.conf.update(
    task_acks_late=True,          # worker 崩了任务不丢，处理完才确认
    worker_prefetch_multiplier=1, # 每次 worker 只领 1 个任务，防止任务分配不均

    # 注意：本机是 solo 池（GPU 场景必须如此，prefork 会因 fork 破坏 CUDA 上下文），
    # solo 池不支持 task_soft_time_limit，以下两行实际不生效，仅作 prefork 环境下的备用配置。
    # 真正的护栏是 vision_agent.py 里 max_new_tokens 的上界 + 前端"超时不判失败"。
    task_soft_time_limit=120,     # 单个任务最多推理 120 秒
    task_time_limit=150,          # 硬超时，防止模型卡死占住唯一的 worker
    include=["app.tasks"],
)
