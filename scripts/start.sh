#!/usr/bin/env bash
# start.sh —— 一键启动 VLA 抓取系统的四个进程
#
# 用法：  bash start.sh
# 停止：  Ctrl+C（会自动把启动的进程都关掉）
#
# 它做四件事，顺序不能乱：
#   1. Redis      队列和结果存储，必须先起来
#   2. Celery     Worker，启动时连接 Redis / 加载配置（云端模式几秒就绪）
#   3. FastAPI    接口服务，接收前端提交的任务
#   4. Gradio     网页界面，最后才起，因为前面三个都要能连上

set -u

# 切到项目根目录（本脚本现在在 scripts/ 下）
cd "$(dirname "$0")/.."

# 如果项目根有 .env，先加载（DeepSeek Key、端口等）
# tr -d '\r'：防止 .env 被 Windows 编辑器存成 CRLF，值末尾多出 \r 导致 host/Key 解析失败
if [ -f ".env" ]; then
    set -a
    . <(tr -d '\r' < ".env")
    set +a
fi

LOG_DIR="data/logs"
mkdir -p "$LOG_DIR"

# ---------- 0. 检查当前 python 有没有装齐依赖 ----------
if ! python -c "import celery, fastapi, gradio, redis" 2>/dev/null; then
    echo "× 当前 python 缺少依赖，或没有激活虚拟环境。"
    echo "  先执行：conda activate vla-backend   （或你用的环境名）"
    exit 1
fi

# ---------- 1. Redis ----------
# 用"端口能不能连上"判断，而不是判断命令在不在：
# 你的 Redis 也可能跑在 Windows 上，WSL 里没有 redis-server 命令但照样能用。
if python -c "import socket,sys; s=socket.socket(); s.settimeout(1); sys.exit(0 if s.connect_ex(('127.0.0.1', 6379))==0 else 1)"; then
    echo "[1/4] Redis 已在运行"
else
    echo "[1/4] 启动 Redis ..."
    if command -v redis-server >/dev/null 2>&1; then
        redis-server --daemonize yes --save "" --appendonly no
        sleep 1
    else
        echo "× 6379 端口连不上，本机也没有 redis-server。请先启动 Redis。"
        exit 1
    fi
fi

# ---------- 2. Celery Worker ----------
# 板块 A 现在只走云端 DeepSeek，不再在 Worker 里加载本地模型；
# 保留 --pool=solo：单进程简单稳定，不会因为 fork 踩到 CUDA 上下文的坑（以后接回本地模型也不用改）。
echo "[2/4] 启动 Celery Worker（云端模式，几秒就绪）..."
celery -A app.celery_app worker --pool=solo -l info > "$LOG_DIR/worker.log" 2>&1 &

# ---------- 3. FastAPI ----------
echo "[3/4] 启动 FastAPI ..."
python -m app.main > "$LOG_DIR/api.log" 2>&1 &
sleep 2

# ---------- 4. Gradio 前端 ----------
echo "[4/4] 启动 Gradio 前端 ..."
python -m web.frontend > "$LOG_DIR/frontend.log" 2>&1 &

# ---------- 退出时清理 ----------
cleanup() {
    echo
    echo "正在停止所有进程 ..."
    kill $(jobs -p) 2>/dev/null
    wait 2>/dev/null
}
trap cleanup INT TERM

echo
echo "================================================"
echo "  全部启动，浏览器打开： http://127.0.0.1:7860"
echo "  日志： data/logs/worker.log  data/logs/api.log  data/logs/frontend.log"
echo "  按 Ctrl+C 停止全部"
echo "================================================"
echo

wait
