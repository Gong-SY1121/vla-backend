# 让 MuJoCo 在 WSL 无 GPU 环境下用 Mesa 的 surfaceless EGL 离屏渲染
# 必须在 import mujoco 之前 import 本文件
# 非 Linux（Windows / macOS）上直接空转：那边的 MuJoCo 用自带的 GLFW 后端就能离屏渲染
import os
import sys

if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")

    SURFACELESS_MESA = 0x31DD

    def _surfaceless_display():
        from mujoco.egl import egl_ext as EGL
        from OpenGL import error

        dpy = EGL.eglGetPlatformDisplayEXT(SURFACELESS_MESA, None, None)
        if not dpy:
            print("[egl_patch] eglGetPlatformDisplayEXT 返回空, err =", hex(EGL.eglGetError()))
            return EGL.EGL_NO_DISPLAY
        try:
            ok = EGL.eglInitialize(dpy, None, None)
        except error.GLError as e:
            print("[egl_patch] eglInitialize 抛错:", e)
            return EGL.EGL_NO_DISPLAY
        if ok != EGL.EGL_TRUE:
            print("[egl_patch] eglInitialize 返回", ok, "err =", hex(EGL.eglGetError()))
            return EGL.EGL_NO_DISPLAY
        print("[egl_patch] Mesa surfaceless EGL 初始化成功")
        return dpy

    import mujoco.egl as _megl

    _megl.create_initialized_egl_device_display = _surfaceless_display
