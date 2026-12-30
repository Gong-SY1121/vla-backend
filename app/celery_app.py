from celery import Celery

# 统一走 app.config：它会加载项目根目录的 .env，
# 这样单独执行 `celery -A app.celery_app worker` 也能拿到 .env 里的 REDIS_URL。
from app.config import REDIS_URL

app = Celery("vla_tasks", broker=REDIS_URL, backend=REDIS_URL)

app.conf.update(
    task_acks_late=True,          # worker 崩了任务不丢，处理完才确认
    worker_prefetch_multiplier=1, # 每次 worker 只领 1 个任务，防止任务分配不均

    # 注意：本项目按 solo 池启动（单进程简单稳定，也避开 prefork fork 破坏 CUDA 上下文的问题）。
    # solo 池不支持 task_soft_time_limit，以下两行实际不生效，仅作将来切回 prefork 时的备用配置。
    # 板块A 只走云端 DeepSeek，真正的超时护栏是 vision_agent.py 里请求的 timeout（VLM_TIMEOUT）+ 前端"超时不判失败"。
    task_soft_time_limit=120,     # 单个任务最多推理 120 秒
    task_time_limit=150,          # 硬超时，防止模型卡死占住唯一的 worker
    include=["app.tasks"],
)
