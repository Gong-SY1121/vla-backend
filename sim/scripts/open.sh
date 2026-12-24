#!/usr/bin/env bash
HERE="$(cd "$(dirname "$0")" && pwd)"
SIM_DIR="$(cd "$HERE/.." && pwd)"
ENV="${CONDA_PREFIX:-$HOME/miniconda3/envs/vla-backend}"
export CONDA_PREFIX=$ENV
export LD_LIBRARY_PATH=$ENV/lib:${LD_LIBRARY_PATH:-}
export LIBGL_DRIVERS_PATH=$ENV/lib/dri
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export LIBGL_ALWAYS_SOFTWARE=1
export __EGL_VENDOR_LIBRARY_DIRS=$ENV/etc/glvnd/egl_vendor.d
cd "$SIM_DIR"
exec "$ENV/bin/python" -m mujoco.viewer --mjcf=assets/franka_emika_panda/my_scene.xml
