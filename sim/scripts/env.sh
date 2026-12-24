# 没激活 conda 时用默认环境路径兜底
export CONDA_PREFIX="${CONDA_PREFIX:-$HOME/miniconda3/envs/vla-backend}"
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}
export LIBGL_DRIVERS_PATH=$CONDA_PREFIX/lib/dri
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export LIBGL_ALWAYS_SOFTWARE=1
export __EGL_VENDOR_LIBRARY_DIRS=$CONDA_PREFIX/etc/glvnd/egl_vendor.d
