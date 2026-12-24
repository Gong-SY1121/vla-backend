# VLA 视觉抓取与 MuJoCo 仿真系统

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.163-009688?logo=fastapi&logoColor=white)
![Celery](https://img.shields.io/badge/Celery-5.7-37814A?logo=celery&logoColor=white)
![Redis](https://img.shields.io/badge/Redis-6379-DC382D?logo=redis&logoColor=white)
![Gradio](https://img.shields.io/badge/Gradio-6.32-F97316?logo=gradio&logoColor=white)
![MuJoCo](https://img.shields.io/badge/MuJoCo-physics-000000)
![DeepSeek](https://img.shields.io/badge/DeepSeek-deepseek--flash-4D6BFE)
![Qwen3-VL-2B](https://img.shields.io/badge/Qwen3--VL--2B-AWQ%204bit-6E56CF)

> 从「看懂一张图」到「让机械臂真的动起来」的端到端小系统，两个板块共用一个后端：
>
> - **板块 A — 视觉问答服务**：图片 + 一句中文 → **抓取坐标**（VLM 推理 + 异步队列服务）
> - **板块 B — MuJoCo 抓取仿真**：一句中文 → Franka 机械臂在物理仿真里**把方块搬到指定位置**

---

## 核心指标

> 以下是 **本地 Qwen3-VL-2B-AWQ** 后端的 v3 基线（`eval/results_v3_refuse.csv`，可复现）。

| 指标（自建 12 张图，33 条有目标样本） | 数值 |
| ---------------------- | ----------------- |
| 精确命中（偏差 < 100 px） | **81.8%**（27/33） |
| 合格命中（偏差 < 200 px） | **90.9%**（30/33） |
| 平均偏差 | 62 px |
| 幻觉（无目标图硬给坐标） | **0/3** |
| 误拒（有目标却说没有） | 9.1%（3/33） |
| 单次推理耗时 | 3.35 s |

评测集：12 张 2048×2048 的桌面图（11 张有目标 + 1 张无目标），每张重复 3 次 → 33 条正样本 + 3 条无目标样本。
指标从 v1 的 27.3% 提升到 v3 的 81.8%，幻觉从 3/3 降到 0/3，演进过程见[第 5 节](#5-评测)。

---

## 1. 它做什么

### 板块 A：图片 + 指令 → 抓取坐标

**输入**：一张图片 + 一句指令（如「找到红色杯子」）

**输出**：

```json
{"action": "grasp", "x": 1027.1, "y": 1005.6}
```

图里确实没有目标时：

```json
{"action": "none"}
```

坐标是**原图像素**，原点左上角，x 向右、y 向下。
模型内部只输出 0~1000 的相对坐标 bbox，中心由服务端算好并换算成像素。

对外 API（`http://127.0.0.1:8000`）：

| 方法与路径 | 作用 | 请求 / 返回 |
|---|---|---|
| `POST /api/vision_qa/submit` | 提交任务，立刻返回 `task_id` | 请求 `{"image_url": "data:image/jpeg;base64,..." 或 http URL 或 本地路径, "prompt": "找到圆锥"}`<br>返回 `{"code": 200, "message": "...", "task_id": "..."}` |
| `GET /api/vision_qa/result/{task_id}` | 轮询结果 | 排队 `202 queued` / 运行 `202 processing`<br>成功 `{"code":200,"status":"success","data":{"action":"grasp","x":1027.1,"y":1005.6}}`<br>失败 `{"code":500,"status":"failed","error_type":"parse_error"\|"image_error","error":"..."}` |
| `POST /api/sim/run` | 启动一次 MuJoCo 仿真 | `{"instruction": "把红色和蓝色的方块搬到空着的地方"}` |
| `GET /api/sim/status` | 查仿真进度 | `data` 含 `state / stage / progress / message / alive / log_tail` |
| `POST /api/sim/stop` | 关掉仿真窗口 | — |

### 板块 B：指令 → MuJoCo 机械臂搬运

一个 Franka Emika Panda 机械臂 + 六个彩色方块放在 MuJoCo 场景里，用一句中文指挥它搬方块：

- 「把紫色方块放到黄色方块左边」
- 「把红色和蓝色的方块搬到空着的地方，一个放左边一个放右边」
- 「搬走蓝色方块」

闭环链路：

1. **看**（`sim/look.py`）：离屏渲染一张 480×640 俯视图，把像素反投影到桌面平面（针孔相机 + 射线–平面求交），按 HSV 色相认出六个方块的真实位置
2. **想**（`sim/brain.py`）：把照片 + 指令交给模型，模型**只做选择**（搬哪个颜色、放到哪个参照物旁边或某个像素点），距离和坐标由程序算并校验（不压方块、不出桌）
3. **做**（`sim/pick_live.py`）：自写阻尼最小二乘 IK，按「伸向 → 下降 → 合爪 → 检查夹住 → 抬起 → 搬运 → 放下 → 松爪」执行；抓空自动重试
4. **交互**：网页上点按钮触发，实时显示阶段进度；也可以看到 MuJoCo 实时窗口

大脑支持三条路（`SIM_BRAIN=auto/cloud/local/rule`）：云端 DeepSeek（云端 key 优先）→ 本地 Qwen3-VL-2B → 纯规则兜底。

---

## 2. 系统架构

```mermaid
flowchart LR
    UI["Gradio 前端 :7860"]

    subgraph A["板块 A：视觉问答服务"]
        API["FastAPI :8000"]
        Q[("Redis :6379")]
        W["Celery Worker --pool=solo"]
        VLM{{"DeepSeek deepseek-flash（默认） / 本地 Qwen3-VL-2B"}}
    end

    subgraph B["板块 B：MuJoCo 仿真"]
        SH["sim/scripts/pick_live.sh（子进程）"]
        L["look.py：离屏拍照 + 反投影 + 认色"]
        BR["brain.py：选目标与落点"]
        PK["pick_live.py：自写 IK 执行搬运"]
    end

    UI -- "POST /api/vision_qa/submit" --> API
    UI -- "GET /api/vision_qa/result/{task_id} 轮询" --> API
    API -- ".delay()" --> Q --> W --> VLM
    W -- "结果写回 Redis" --> Q
    API -- "读任务状态" --> Q

    UI -- "POST /api/sim/run" --> API
    API -- "subprocess.Popen" --> SH --> L --> BR --> PK
    UI -- "GET /api/sim/status 轮询" --> API
```

为什么拆成这样：

| 角色 | 为什么不能省 |
|---|---|
| Redis | 把「接单」和「干活」解耦。模型一次只算一张图，任务排队等着，不会把 HTTP 请求憋死 |
| Celery Worker | 真正调用模型的地方。**绝不放在 API 进程里**，否则每个请求都要重新加载（本地模式） |
| FastAPI | 只做收发，不碰模型。收到就入队，立刻返回 `task_id` |
| Gradio | 纯界面，不参与推理 |
| 仿真子进程 | MuJoCo 窗口（GLFW）要主线程；崩了只死这个子进程，**不会把 7860/8000 带挂**；关窗口只要杀进程组 |

**两条硬约束**：

- 本地模式时 Celery Worker 必须用 `--pool=solo`。默认的 prefork 池会 fork 子进程，而 fork 会破坏 CUDA 上下文（报 `Cannot re-initialize CUDA in forked subprocess`）。
  代价：solo 池不支持 `task_soft_time_limit`，`celery_app.py` 里那两行超时实际不生效 —— 真正的护栏是 `max_new_tokens` 上界 + 前端「超时不判失败」。
- 网页触发的仿真子进程里不给 CUDA、也不加载本地 VLM（`CUDA_VISIBLE_DEVICES=""`、`SIM_NO_LOCAL_VLM=1`）：在 WSL 上「本地模型权重加载 + 同进程 MuJoCo」会把整个 WSL 带崩（实测停在 `Loading weights: 57%`）。仿真大脑优先走云端或规则版。

---

## 3. 目录结构

```
vla-backend/
├── README.md
├── requirements-core.txt      手写的核心依赖（够跑服务）
├── requirements.txt           本次验证环境的完整 pip freeze 快照
├── .env.example               运行时配置模板（复制成 .env 用，.env 不进 git）
├── .gitattributes             统一 LF，避免 .sh 在 WSL 下带 \r
├── scripts/
│   └── start.sh               一键启动四个进程（Redis → Celery → FastAPI → Gradio）
├── app/                       ===== 板块 A：视觉问答服务 =====
│   ├── main.py                FastAPI 入口（vision_qa 两个接口）
│   ├── celery_app.py          Celery 配置（Redis broker、solo 池约束）
│   ├── tasks.py               异步任务：调模型 + 组织返回契约（唯一契约定义处）
│   ├── vision_agent.py        模型封装：cloud / local 双后端、prompt、坐标换算
│   ├── utils.py               JSON 提取与校验（文件末尾带自测用例）
│   ├── config.py              统一配置（.env 读取、模型路径、端口、Redis）
│   └── sim_router.py          板块 B 的后端桥接（/api/sim/* 三个接口）
├── web/
│   └── frontend.py            Gradio 界面（板块 A 抓取 + 板块 B 仿真）
├── sim/                       ===== 板块 B：MuJoCo 仿真 =====
│   ├── brain.py               看照片 + 听指令 → 决定搬哪块、放哪
│   ├── look.py                离屏拍照 + 像素反投影 + 认方块位置
│   ├── pick_live.py           实时窗口执行搬运（自写 IK + 抓取检测 + 重试）
│   ├── egl_patch.py           WSL 无显卡时的 Mesa 软件渲染补丁
│   ├── scripts/               env.sh / open.sh / pick_live.sh
│   └── assets/franka_emika_panda/   机械臂与场景模型（MuJoCo Menagerie）
├── eval/                      ===== 板块 A 的评测 =====
│   ├── eval.py                评测脚本（跑一遍出全部指标）
│   ├── label_tool.py          标注工具（Gradio :7861）
│   ├── labels.json            真值（每张图的框，或 "expect": "none"）
│   ├── images/                测试图 12 张
│   └── results*.csv           三版基线明细（results.csv 为最近一次评测输出）
├── tests/
│   └── test_vision_agent.py   单次调用 VisionAgent 的小脚本
├── outputs/                   运行生成物（look.png 等，已忽略）
└── data/                      运行数据（logs/、dump.rdb 等，已忽略）
```

---

## 4. 快速开始

### 4.1 环境要求

| | 要求 |
| --- | --- |
| 系统 | Linux / WSL2（Windows 原生可跑板块 A，板块 B 建议 WSL） |
| Python | 3.10+ |
| Redis | 本机 6379 端口 |
| 板块 A · 云端模式（默认） | 无需 GPU、无需下载权重，**只要有 `DEEPSEEK_API_KEY`**（不 import torch） |
| 板块 A · 本地模式 | GPU 8 GB 显存起（本项目在 RTX 4060 Laptop 8GB 上验证），需下载 Qwen3-VL-2B-AWQ 权重 |
| 板块 B · 仿真 | 需要 `mujoco`（`pip install mujoco`），WSL 下用 Mesa EGL 离屏渲染 |

依赖说明：`requirements-core.txt` 是核心依赖（torch、transformers、fastapi、celery、redis、gradio、matplotlib 等）；`requirements.txt` 是当前环境的完整快照，换机器建议按自己的环境重新 `pip freeze`。

**本地模型权重（仅本地模式需要）**：从 ModelScope / HuggingFace 下载 `Qwen3-VL-2B-Instruct-AWQ`（4bit 量化），放到 `MODEL_PATH` 指向的目录（里边应有 `config.json`、`*.safetensors`、tokenizer 相关 json）。

### 4.2 配置 `.env`

```bash
git clone https://github.com/Gong-SY1121/vla-backend.git
cd vla-backend
cp .env.example .env
# 编辑 .env，至少填上 DEEPSEEK_API_KEY
```

| 变量 | 作用 | 默认 |
|---|---|---|
| `DEEPSEEK_API_KEY` | 板块 A 云端大脑 + 板块 B 大脑的 Key | 空 |
| `VLM_BACKEND` | 板块 A 后端：`cloud` / `local`（`auto` = 有 Key 用云端，否则本地） | 模板里是 `cloud` |
| `MODEL_PATH` | 本地 Qwen3-VL-2B 权重目录 | `~/wrc/models/qwen3-vl-2b-awq-4bit` |
| `API_PORT` / `FRONTEND_PORT` | 后端 / 前端端口 | `8000` / `7860` |
| `REDIS_URL` | Redis 地址 | `redis://localhost:6379/0` |
| `SIM_BRAIN` | 仿真大脑：`auto` / `cloud` / `local` / `rule` | `auto` |
| `SIM_USE_GPU` / `SIM_WINDOW` / `SIM_NO_LOCAL_VLM` | 仿真是否用 GPU / 弹窗 / 加载本地 VLM | `0` / `1` / `1` |

`.env` 已在 `.gitignore` 中，不会被提交。

### 4.3 启动

```bash
conda activate vla-backend      # 你的虚拟环境
bash scripts/start.sh
```

脚本按顺序起 Redis → Celery → FastAPI → Gradio，日志写在 `data/logs/`。

- **云端模式**秒开，看到日志出现这句就可以操作了：
  ```
  grep "云端大脑模式" data/logs/worker.log
  ```
- **本地模式**（`.env` 里 `VLM_BACKEND=local`）要**等 30 秒左右**加载模型：
  ```
  grep -E "模型准备就绪|预热完成" data/logs/worker.log
  ```

然后浏览器打开 `http://127.0.0.1:7860`：

- 上半区「🦾 执行抓取」：上传图片 + 输指令 → 点「🚀 执行抓取」→ 右侧显示标注了抓取点的图和执行日志；
- 下半区「🎮 MuJoCo 仿真」：输入仿真指令 → 点「🤖 在仿真里搬一次」→ 弹出仿真窗口，机械臂自己搬；点「🛑 关掉仿真窗口」结束。

**手动启动**（想分别看日志时，都在项目根目录执行）：

```bash
redis-server                                          # 或用系统服务
celery -A app.celery_app worker --pool=solo -l info   # 终端 1
python -m app.main                                    # 终端 2
python -m web.frontend                                # 终端 3
```

### 4.4 单独跑板块 B（不经过网页）

```bash
bash sim/scripts/pick_live.sh "把紫色方块放到黄色方块左边"
```

脚本会自动加载项目根的 `.env` 和 `sim/scripts/env.sh` 里的渲染环境变量，用 `$CONDA_PREFIX/bin/python` 运行（需要先 `conda activate` 对应环境）；指令省略时用默认指令。

---

## 5. 评测

```bash
python eval/eval.py                  # 正常评一遍（加载当前后端）
python eval/eval.py --repeat 3       # 每张图跑 3 次，额外给出稳定性 σ
python eval/eval.py --mock           # 不加载模型，用假数据验证统计逻辑本身
python eval/eval.py --limit 3        # 只测前 3 张，试水
```

跑完打印汇总，明细写进 `eval/results.csv`（会覆盖旧结果，想留档先复制一份）。标注新图用 `python eval/label_tool.py`，浏览器开 `http://127.0.0.1:7861`。

### 指标含义

| 指标 | 怎么算 | 说明 |
| --- | --- | --- |
| 框内命中 | 预测点落在真值框里 | 阈值太松，只作参考 |
| **精确命中** | 到真值框中心的距离 < 100 px | **主指标** |
| 合格命中 | 距离 < 200 px | 勉强可用 |
| 平均偏差 | 距离的平均值 | 看整体偏移 |
| 中心化率 | 落在画面中心 150 px 内 | 太高说明模型在偷懒给中心 |
| 误拒 | 有目标却说 `none` | 越低越好 |
| 正确拒识 | 无目标说 `none` | 越高越好 |
| 幻觉 | 无目标却给坐标 | 越低越好 |

同一条样本跑多次会额外给出坐标标准差 σ。本地模型**σ 必须为 0**，不为 0 说明采样没关，模型在随机猜。

### 三版基线的变化（本地 Qwen3-VL-2B）

| 版本 | 改了什么 | 精确命中 | 合格命中 | 平均偏差 | 幻觉 |
| -- | ----------------- | --------- | ----- | ------ | ------- |
| v1 | 输出单个点 `(x, y)` | 27.3% | 54.5% | 212 px | 3/3 |
| v2 | **输出 bbox，服务端取框中心** | **81.8%** | 100% | 73 px | 3/3 |
| v3 | **加 `none` 拒识出口** | 81.8% | 90.9% | 62 px | **0/3** |

v3 的合格命中从 100% 掉到 90.9%，是因为 `10_desk_earphones.jpg` 被模型弃权了 —— 它在 v2 里本来就偏 177 px（最差的一张），不算退步。明细分别存档在 `eval/results_v2_bbox.csv`、`eval/results_v3_refuse.csv`，`eval/results.csv` 为最近一次运行输出。

复现 v3：

```bash
python eval/eval.py --repeat 3
```

期望看到：`精确命中 27/33 = 81.8%`、`正确拒识 3/3`、`幻觉 0/3`、`解析失败 0/36`、σ 全为 0。

> ⚠️ 这份表是**本地 2B 模型**的基线。切到云端 DeepSeek 后要重跑一次 `eval.py` 建新的基线再比较；云端即使 `temperature=0` 也不保证逐字一致，σ 可能不为 0。

---

## 6. 设计要点（踩过的坑）

每条都对应一次真实的失败，后来者最容易改错的地方：

1. **坐标是 0~1000 的相对值**，不是像素。换算是 `x / 1000 * 原图宽`。所以 `1024.0` 这个输出值，对应 2048 宽图的 500/1000 处。
2. **本地后端的 `do_sample=False` 必须保留**。不关采样时同一张图每次结果都不同——第一次评测就出现过「第 12 张图三次给三个不同坐标」。
3. **prompt 里的示例坐标会被照抄**。所以「下面只是格式示意……不要照抄」不能删。曾经模型遇到不会的图就吐示例值。
4. **prompt 里不能出现「图像正中心是 {x:500, y:500}」**。本意是讲坐标系，实际是给了模型一个「不会答就填这个」的默认答案——当时 5 张图全部输出 `(500,500)`，占了 45% 的样本。
5. **让模型输出 bbox，而不是一个点**，是精度提升最大的改动。框带范围信息，模型没法用「中心 = 500」糊弄；中心在服务端算 `(x1+x2)/2`，**对外接口不变**，前端和下游一个字节都不用改。
6. **`none` 出口必须有**。原契约里 x/y 必填，模型没有「拒绝」这个选项，因此无目标图 100% 编坐标。加了出口后幻觉 3/3 → 0/3。
7. **拒识不是失败**。指令有歧义时它会弃权：图里有充电盒和耳机，说「找到耳机」它说没有，说「找到白色耳机充电盒」就精确命中。这是设计行为，不是 bug。
8. **模型输出要防御式解析**（`app/utils.py`）：先正则抠 JSON、查 `action` 白名单、要求 bbox 是 0~1000 的 4 个数字且 `x1<x2`、`y1<y2`，还拒绝宽高 < 5 的「退化框」。解析失败返回 `PARSE_ERROR:原因`，上层分 `parse_error` / `image_error` 记录。
9. **云端失败不静默降级**。`VLM_BACKEND=cloud` 时请求失败直接报错，不会偷偷换一个模型继续答——否则指标就混了，也没法发现问题。
10. **前端超时不判失败**。等 60 秒还在算就提示「任务仍在后台」，而不是报错。
11. **`server_name` 必须写 IP**，不能写主机名，否则启动时报 `gaierror`；读 `.env` 要 `tr -d '\r'`，Windows 编辑器存成 CRLF 会让 `FRONTEND_HOST="127.0.0.1\r"` 直接启动失败。
12. **画完图要 `plt.close(fig)`**，否则 matplotlib 的全局列表会一直攒着，每跑一次泄漏一张图。
13. **仿真必须隔离在子进程里，并且不碰本地 GPU 模型**。网页触发时给子进程 `CUDA_VISIBLE_DEVICES=""`、`SIM_NO_LOCAL_VLM=1`，停止用 `killpg` 杀整个进程组；否则 WSL 上「加载权重 + 同进程 MuJoCo」会把整个 WSL 带崩。

---

## 7. 已知限制

- **评测集只有 12 张图**。比例每变 1 条就是 3 个百分点，所以「81.8% → 85%」这种量级的差异，这个样本量分不出来。
- **只支持单目标**，输出一个点，不给候选。
- **只输出 2D 像素坐标**：没有深度，也没有相机内参、手眼标定，不能直接驱动真实机械臂。
- **上方指标是本地 2B 模型的**；云端 DeepSeek 基线尚未重跑，云端 `temperature=0` 也不保证逐字复现，断网/没额度时需要切回 `local`。
- **本地模式吃显存**：8 GB 显存机器上被其他进程占用一部分时，解压 4bit 权重会 OOM；CPU 推理要 20~40 s。
- **极小 / 低对比度物体不可靠**：白色物体放白桌上容易被拒识。
- **solo 池下超时配置不生效**，只能靠 `max_new_tokens` 兜底。
- **板块 B 只在仿真里**：动作是手写的阻尼最小二乘 IK 时序（不是模型输出的动作），尚未做 Sim-to-Real。

---

## 8. 后续方向

- **从「输出抓取点」到「输出动作」**：让 VLA 直接生成末端执行器位姿 / 轨迹，而不是只给一个像素点再交给手写剧本
- **深度 + 手眼标定 + 真机闭环**：把 `pick_live.py` 的执行层接到实机（或 ROS2），完成 Sim-to-Real
- **扩充评测集**：多目标、遮挡、杂乱桌面；建立「云端 DeepSeek vs 本地 Qwen3-VL-2B」的对照基线
- **用策略/学习替代手写状态机与 IK 剧本**
