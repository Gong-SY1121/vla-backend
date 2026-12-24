"""sim_router.py —— 把 MuJoCo 仿真挂到现有 FastAPI 后端上的三个接口

用法（网页上点按钮，或者 curl 都行）：
    POST /api/sim/run      {"instruction": "把红色和蓝色的方块搬到空处"}
    GET  /api/sim/status                         # 查进度
    POST /api/sim/stop                           # 关掉仿真窗口

流程：
    前端按钮 → POST /api/sim/run → 这里用子进程启动 sim/scripts/pick_live.sh
    （会弹出 MuJoCo 实时窗口、机械臂自己动）→ 前端每 0.5 秒查一次 status 看阶段。

为什么用"子进程"而不是在 FastAPI 里直接跑仿真：
  1. MuJoCo 的窗口（GLFW）要在自己进程的主线程里开，塞进 FastAPI 的事件循环/线程池容易崩；
  2. 仿真崩了只死掉这个子进程，不会把 7860 / 8000 这些服务带挂；
  3. "关掉窗口"只要杀掉这个子进程就行，干净。
"""
import os
import json
import time
import signal
import subprocess
from pathlib import Path

from fastapi import APIRouter
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent   # vla-backend 项目根目录
SIM_DIR = ROOT / "sim"
PICK_SH = SIM_DIR / "scripts" / "pick_live.sh"
LOG_DIR = ROOT / "data" / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
STATUS_FILE = LOG_DIR / "sim_status.json"       # pick_live.py 会把进度写到这里
LOG_FILE = LOG_DIR / "sim.log"                  # 仿真的打印日志（出错时看它）

router = APIRouter()
_proc = None                                    # 当前这一次仿真的子进程（同时只允许跑一个）


class SimRequest(BaseModel):
    instruction: str = ""


def _alive():
    """子进程还活着吗（窗口没关就算活着）"""
    return _proc is not None and _proc.poll() is None


def _returncode():
    """子进程的退出码：还没结束返回 None；负数表示被信号杀死（-11 段错误、-9 被 kill、-6 abort）"""
    if _proc is None:
        return None
    _proc.poll()                    # 顺手回收一下，保证 returncode 有值
    return _proc.returncode


def _read_status():
    try:
        return json.loads(STATUS_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _tail(n=8):
    """读日志最后几行，失败时网页上能直接看到原因"""
    try:
        lines = LOG_FILE.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(lines[-n:])
    except Exception:
        return ""


@router.post("/api/sim/run")
def sim_run(req: SimRequest):
    global _proc
    if _alive():
        return {"code": 409, "message": "上一次仿真的 MuJoCo 窗口还开着，先关掉它（或点 🛑）再点"}
    try:
        STATUS_FILE.unlink()                    # 清掉上一次留下的进度
    except FileNotFoundError:
        pass
    env = os.environ.copy()
    env["SIM_STATUS_FILE"] = str(STATUS_FILE)  # 告诉 pick_live.py：把进度写进这个文件
    env["PYTHONUNBUFFERED"] = "1"              # 让打印及时写进 sim.log（不然要等进程结束才落盘）
    env["PYTHONFAULTHANDLER"] = "1"            # 万一 C 层段错误，Python 会把崩溃栈打到 stderr（sim.log）
    # 关键：这台机器的 WSL 半虚拟化 GPU 驱动（dxg）不稳，子进程一用 CUDA 做模型推理，
    # 会把整个 WSL 虚拟机带崩（所有终端一起消失，Windows 报 0xC00000FD）。
    # 实测把 CUDA 屏蔽掉、让 Qwen3-VL 走 CPU 就完全稳，而且 2B 模型在 CPU 上也只要十几秒。
    # 想改回 GPU 推理：启动 app.py 前 export SIM_USE_GPU=1
    if os.environ.get("SIM_USE_GPU", "") != "1":
        env["CUDA_VISIBLE_DEVICES"] = ""       # 空字符串 = 子进程看不到显卡 → device_map=auto 自动选 CPU
    # 网页触发也弹 MuJoCo 实时窗口（pick_live.py 里只有 SIM_SHOW_WINDOW=1 才会在带状态文件时弹窗）。
    # 之前 WSL 崩溃的元凶其实是 GPU 推理（日志停在"Decompressing model"），窗口一直没问题；
    # 现在模型走 CPU，窗口可以正常弹出来看动画。想改回纯后台无窗口：启动 app.py 前 export SIM_WINDOW=0
    if os.environ.get("SIM_WINDOW", "1") != "0":
        env["SIM_SHOW_WINDOW"] = "1"
    # 网页触发的仿真进程里不要加载本地 Qwen3-VL：会和 API Worker 里的那份抢资源，
    # 实测在 WSL 上会在加载权重途中把整个 WSL 会话带崩（日志停在 Loading weights）。
    # 想强制让仿真走本地模型：启动 app 前 export SIM_NO_LOCAL_VLM=0
    env["SIM_NO_LOCAL_VLM"] = os.environ.get("SIM_NO_LOCAL_VLM", "1")
    log_f = open(LOG_FILE, "wb")
    _proc = subprocess.Popen(
        ["bash", str(PICK_SH), req.instruction],
        cwd=str(SIM_DIR), env=env,
        stdin=subprocess.DEVNULL,              # 不继承服务进程的终端输入，少一层环境耦合
        stdout=log_f, stderr=subprocess.STDOUT,
        start_new_session=True,                 # 独立进程组，方便一次把 bash+python+窗口都杀掉
    )
    log_f.close()
    # 等它把第一份状态写出来（最多等 20 秒：里面还要拍照、问大脑）
    for _ in range(200):
        if _read_status():
            break
        if not _alive():
            break
        time.sleep(0.1)
    if not _alive() and _returncode() not in (None, 0):
        # 子进程刚启动就退了：把退出码和日志尾巴一起告诉网页，不用再去翻文件
        rc = _returncode()
        why = ("被信号 %d 杀掉" % (-rc)) if rc < 0 else ("返回码 %d" % rc)
        return {"code": 500, "message": "仿真进程一启动就退出了（%s）：\n%s" % (why, _tail(6))}
    return {"code": 200, "message": "仿真已启动（CPU 想清楚后就会弹出 MuJoCo 窗口，约 20~60 秒）"}


@router.get("/api/sim/status")
def sim_status():
    s = _read_status()
    alive = _alive()
    rc = _returncode()
    if not s:
        s = {"state": "running" if alive else "idle", "stage": "", "progress": 0.0,
             "message": ""}
    if not alive and s.get("state") not in ("idle", "done", "closed", "failed", "stopped"):
        # 进程已经没了，状态却还停在 running → 说明中途死掉了
        s["state"] = "failed"
        if rc is not None and rc < 0:
            s["message"] = "仿真进程被信号 %d 杀掉（-11 段错误 / -9 被杀 / -6 abort），看 data/logs/sim.log" % (-rc)
        elif rc:
            s["message"] = "仿真进程退出，返回码 %d（看 data/logs/sim.log）" % rc
        else:
            s["message"] = s.get("message") or "仿真进程已退出（看 data/logs/sim.log）"
    s["alive"] = alive
    s["returncode"] = rc
    s["pid"] = _proc.pid if _proc is not None else None
    s["log_tail"] = _tail()
    return {"code": 200, "data": s}


@router.post("/api/sim/stop")
def sim_stop():
    global _proc
    if not _alive():
        return {"code": 200, "message": "现在没有在跑的仿真"}
    try:
        os.killpg(os.getpgid(_proc.pid), signal.SIGTERM)   # 杀整个进程组
    except Exception:
        try:
            _proc.terminate()
        except Exception:
            pass
    for _ in range(30):
        if not _alive():
            break
        time.sleep(0.1)
    _proc = None
    try:                                       # 状态也改成"已关闭"，网页刷新一眼就能看到
        s = _read_status()
        s.update(state="closed", message="已手动关闭仿真窗口")
        STATUS_FILE.write_text(json.dumps(s, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass
    return {"code": 200, "message": "已关掉仿真窗口"}
