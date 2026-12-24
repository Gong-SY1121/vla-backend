#!/usr/bin/env bash
# pick_live.sh —— 在 sim/ 目录下启动实时仿真（由 app/sim_router.py 或手动调用）
#
# 用法（在项目根目录）：
#   bash sim/scripts/pick_live.sh
#   bash sim/scripts/pick_live.sh "把红色和蓝色方块搬到空处"
#
# 说明：本脚本不保存任何密钥；DEEPSEEK_API_KEY 等请写在项目根目录的 .env 里，
#       或者提前 export 到环境变量中。
set -u

HERE="$(cd "$(dirname "$0")" && pwd)"
SIM_DIR="$(cd "$HERE/.." && pwd)"
ROOT="$(cd "$SIM_DIR/.." && pwd)"

# 读取项目根目录下的 .env（如果有）；tr -d '\r' 兼容 Windows 的 CRLF 换行
if [ -f "$ROOT/.env" ]; then
    set -a
    . <(tr -d '\r' < "$ROOT/.env")
    set +a
fi

# WSL / Mesa 渲染所需环境变量（LD_LIBRARY_PATH、MUJOCO_GL 等）
. "$HERE/env.sh"

cd "$SIM_DIR"
exec "$CONDA_PREFIX/bin/python" -u pick_live.py "$@"
