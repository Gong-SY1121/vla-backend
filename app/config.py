"""config.py —— 全项目统一配置

把"换个环境就必须改"的东西集中在这一个文件里。
其余文件一律 `from app.config import XXX`，不再各自写死路径和端口。

改配置的三种方式（优先级从高到低）：
  1. 环境变量：DEEPSEEK_API_KEY=sk-xxx python -m app.main
  2. 直接改本文件里的默认值
  3. 什么都不做，用默认值

为什么值得单独一个文件：
  以前端口、Redis 地址散写在 celery_app.py、app.py、frontend.py 里，
  REDIS_URL 写在 celery_app.py，端口写在 app.py 和 frontend.py。
  换台机器要改五个地方，漏一个就跑不起来，而且报错往往看不懂。
"""

import os
from pathlib import Path

# ---------- 读取项目根目录的 .env（可选）----------
# start.sh / pick_live.sh 也会加载 .env；这里再兜一层，
# 让 `python -m app.main`、`python eval/eval.py` 这类手动启动也能拿到 Key。
_ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv(path):
    if not path.exists():
        return
    try:
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[7:].strip()
            if "=" not in line:
                continue
            k, v = line.split("=", 1)
            k, v = k.strip(), v.strip().strip('"').strip("'")
            if k:
                # 清掉 Windows CRLF 残留的 \r（已被 shell source 进环境的值也一并修）
                v = v.strip("\r")
                if k not in os.environ:
                    os.environ[k] = v
                else:
                    os.environ[k] = os.environ[k].strip("\r")
    except Exception:
        pass


_load_dotenv(_ROOT / ".env")

# ---------- 板块A 大脑：只用云端 DeepSeek ----------
VLM_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
VLM_BASE_URL = os.getenv("VLM_BASE_URL", "https://api.deepseek.com")
VLM_MODEL = os.getenv("VLM_MODEL", "deepseek-flash")
VLM_TIMEOUT = int(os.getenv("VLM_TIMEOUT", "60"))
VLM_MAX_TOKENS = int(os.getenv("VLM_MAX_TOKENS", "128"))


# ---------- Redis（Celery 的消息队列 + 结果存储）----------
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")

# ---------- FastAPI 后端 ----------
API_HOST = os.getenv("API_HOST", "127.0.0.1")
API_PORT = int(os.getenv("API_PORT", "8000"))
API_BASE = f"http://{API_HOST}:{API_PORT}"

# ---------- Gradio 前端 ----------
# 注意：必须写具体的 IP（127.0.0.1），不能写主机名。
# 写错会在启动时抛 gaierror: Name or service not known。
FRONTEND_HOST = os.getenv("FRONTEND_HOST", "127.0.0.1")
FRONTEND_PORT = int(os.getenv("FRONTEND_PORT", "7860"))

# ---------- 前端轮询 ----------
# 前端每隔几秒问一次"算完了没"，最多问多少次
POLL_INTERVAL = float(os.getenv("POLL_INTERVAL", "1"))
POLL_TIMES = int(os.getenv("POLL_TIMES", "60"))
