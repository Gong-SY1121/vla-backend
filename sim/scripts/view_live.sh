#!/usr/bin/env bash
# view_live.sh —— 在 MuJoCo 实时窗口里看 3D 定位效果（可鼠标拖动旋转）
#
# 用法（在项目根目录）：
#   bash sim/scripts/view_live.sh                  # 默认场景 B：红 +60mm、蓝 +120mm（静态）
#   bash sim/scripts/view_live.sh --play           # 动态：方块掉到桌上、绿点跟随、自动循环
#   bash sim/scripts/view_live.sh --scene A        # 全部在桌面
#   bash sim/scripts/view_live.sh --scene C        # 抬高 + 倾斜检测
#   bash sim/scripts/view_live.sh --lift red=0.10  # 自定义抬高（米）
#
# 只在 WSL 终端里手动运行：网页/后端触发弹窗会把 WSLg 带崩（见 pick_live.py 注释）。
set -u

HERE="$(cd "$(dirname "$0")" && pwd)"
SIM_DIR="$(cd "$HERE/.." && pwd)"

# WSL / Mesa 渲染所需环境变量（LD_LIBRARY_PATH、MUJOCO_GL 等）
. "$HERE/env.sh"

cd "$SIM_DIR"
exec "$CONDA_PREFIX/bin/python" -u view_live.py "$@"
