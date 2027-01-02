# VLA 视觉抓取与 MuJoCo 仿真系统

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.163-009688?logo=fastapi&logoColor=white)
![Celery](https://img.shields.io/badge/Celery-5.7-37814A?logo=celery&logoColor=white)
![Redis](https://img.shields.io/badge/Redis-6379-DC382D?logo=redis&logoColor=white)
![Gradio](https://img.shields.io/badge/Gradio-6.32-F97316?logo=gradio&logoColor=white)
![MuJoCo](https://img.shields.io/badge/MuJoCo-physics-000000)
![DeepSeek](https://img.shields.io/badge/DeepSeek-deepseek--flash-4D6BFE)

> 从「看懂一张图」到「让机械臂真的动起来」的端到端小系统，两个板块共用一个后端：
>
> - **板块 A — 视觉问答服务**：图片 + 一句中文 → **抓取坐标**（云端 VLM 推理 + 异步队列服务）
> - **板块 B — MuJoCo 抓取仿真**：一句中文 → Franka 机械臂在物理仿真里**把方块搬到指定位置**

---

## 核心指标（云端基线）

> **模型**：DeepSeek `deepseek-flash`（`https://api.deepseek.com`）　**日期**：2026-12-30　**配置**：`temperature=0`、关闭 thinking、`--repeat 3`
> **来源**：`eval/results_cloud_v1.csv`（由 `python eval/eval.py --repeat 3 --out eval/results_cloud_v1.csv` 生成）

| 指标（自建 12 张图，33 条有目标样本 + 3 条无目标样本） | 数值 |
| ---------------------- | ----------------- |
| 精确命中（偏差 < 100 px） | **93.9%**（31/33） |
| 合格命中（偏差 < 200 px） | **100%**（33/33） |
| 框内命中 | 100%（33/33） |
| 平均偏差 | 60 px（中位数 64 px） |
| 幻觉（无目标图硬给坐标） | **0/3** |
| 正确拒识（无目标说没有） | 3/3 |
| 误拒（有目标却说没有） | 0/33 |
| 多次重复稳定性 | σx/σy 最大 7.2 px（6/11 张图 σ=0，0 张 > 20 px） |
| 单次推理耗时 | 1.96 s（最快 1.23 s / 最慢 3.05 s） |

评测集：12 张 2048×2048 的桌面图（11 张有目标 + 1 张无目标），每张重复 3 次 → 33 条正样本 + 3 条无目标样本。

**与本地 v3 基线（`eval/results_v3_refuse.csv`，Qwen3-VL-2B，已移除）对比**：精确命中 81.8% → 93.9%，误拒 3/33 → 0/33，耗时 3.35 s → 1.96 s；幻觉两侧均为 0/3。演进过程见[第 5 节](#5-评测)。
注意 `10_desk_earphones.jpg` 仍是偏差最大的一张（91.5–107.6 px，3 次重复还有约 7 px 的抖动），且**中心化率 45.5%**——近一半预测点落在画面中心 150 px 内，说明模型对居中的目标有偏置，需要扩样后分区验证。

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
- 「把红色方块放到蓝色方块上面」（单层叠放，见第 5 节「叠放」）
- 「把所有方块放到蓝色区域」「把蓝色方块放到红色区域」（桌角区域，见第 5 节「桌角区域」）
- 「搬走蓝色方块」

闭环链路：

1. **看**（`sim/look.py`）：离屏渲染一张 640×480 俯视 RGB-D 图（`sim/depth.py` 一次出图并自检深度单位），用每个像素自己的深度反投影成 3D 点（`sim/geometry.py` 针孔相机模型），按 HSV 色相认出六个方块、取顶面点云算 3D 中心——不假设方块一定躺在桌面上，被抬高或叠放也能定位
2. **想**（`sim/brain.py`）：把照片 + 指令交给模型，模型**只做选择**（搬哪个颜色、放到哪个参照物旁边 / 某个像素点 / 某个方块上面 / 桌角的红蓝区域里），距离和坐标由程序算并校验（不压方块、不出桌）
3. **做**（`sim/pick_live.py`）：自写阻尼最小二乘 IK，按「伸向 → 下降 → 合爪 → 检查夹住 → 抬起 → 搬运 → 放下 → 松爪」执行；大范围移动走关节空间规划 + 关节插值，抓空自动重试
4. **交互**：网页上点按钮触发，实时显示阶段进度；也可以看到 MuJoCo 实时窗口

仿真大脑有两条路（`SIM_BRAIN=auto/cloud/rule`）：配了 Key 就走**云端 DeepSeek**（与板块 A 共用 `DEEPSEEK_API_KEY`），没 Key 或调用失败就用**纯规则兜底**（认颜色 + 认方位）。

---

## 2. 系统架构

```mermaid
flowchart LR
    UI["Gradio 前端 :7860"]

    subgraph A["板块 A：视觉问答服务"]
        API["FastAPI :8000"]
        Q[("Redis :6379")]
        W["Celery Worker --pool=solo"]
        VLM{{"DeepSeek deepseek-flash（云端）"}}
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
| Celery Worker | 真正调用云端模型的地方。**不放在 API 进程里**，云端往返的几秒不会阻塞接口；突发请求也能排队缓冲 |
| FastAPI | 只做收发，不碰模型。收到就入队，立刻返回 `task_id` |
| Gradio | 纯界面，不参与推理 |
| 仿真子进程 | MuJoCo 窗口（GLFW）要主线程；崩了只死这个子进程，**不会把 7860/8000 带挂**；关窗口只要杀进程组 |

**两条工程约束**：

- Worker 仍用 `--pool=solo` 启动：单进程、不 fork，稳定且便于看日志（历史上本地模型用 prefork 池会破坏 CUDA 上下文，以后若再接回本地模型也不用改）。
  代价：solo 池不支持 `task_soft_time_limit`，`celery_app.py` 里那两行超时实际不生效 —— 超时护栏是云端请求的 `VLM_TIMEOUT`（默认 60s）+ 前端「超时不判失败」。
- 仿真大脑只走云端 DeepSeek 或规则保底，**不在仿真子进程里加载任何本地模型**：曾在 WSL 上「本地 VLM 权重加载 + 同进程 MuJoCo 窗口」把整个 WSL 带崩（日志停在 `Loading weights: 57%`），现在本地模型已彻底移除。

---

## 3. 目录结构

```
vla-backend/
├── README.md
├── requirements-core.txt      手写的核心依赖（够跑板块 A 服务与板块 B 仿真）
├── requirements.txt           本次验证环境的完整 pip freeze 快照（含历史依赖）
├── .env.example               运行时配置模板（复制成 .env 用，.env 不进 git）
├── .gitattributes             统一 LF，避免 .sh 在 WSL 下带 \r
├── scripts/
│   └── start.sh               一键启动四个进程（Redis → Celery → FastAPI → Gradio）
├── app/                       ===== 板块 A：视觉问答服务 =====
│   ├── main.py                FastAPI 入口（vision_qa 两个接口 + 挂载仿真路由）
│   ├── celery_app.py          Celery 配置（Redis broker、solo 池说明）
│   ├── tasks.py               异步任务：调模型 + 组织返回契约（唯一契约定义处）
│   ├── vision_agent.py        云端模型封装：prompt、DeepSeek HTTP 调用、坐标换算
│   ├── utils.py               JSON 提取与校验（文件末尾带自测用例）
│   ├── config.py              统一配置（.env 读取、DeepSeek Key/模型、端口、Redis）
│   └── sim_router.py          板块 B 的后端桥接（/api/sim/* 三个接口）
├── web/
│   └── frontend.py            Gradio 界面（板块 A 抓取 + 板块 B 仿真）
├── sim/                       ===== 板块 B：MuJoCo 仿真 =====
│   ├── brain.py               看照片 + 听指令 → 决定搬哪块、放哪（可带会话记忆上下文）
│   ├── sim_memory.py          会话记忆：历史指令 / 上次位置 / 代词「它」解析（纯 Python）
│   ├── look.py                离屏拍照 + 深度反投影 + 认方块 3D 位置
│   ├── grasp_pose.py          从顶面点云估 yaw、构造 6-DoF 抓取位姿（纯 numpy）
│   ├── depth.py               离屏 RGB-D 渲染 + 深度单位自检（米 / 归一化自动识别）
│   ├── geometry.py            针孔相机模型（投影 / 反投影 / 平面兜底，纯 numpy）
│   ├── pick_live.py           实时窗口执行搬运（自写 IK + 大范围移动关节空间规划 + 6-DoF 抓取位姿 + 抓取检测 + 重试）
│   ├── collision_watch.py     搬运过程擦碰监测（非目标方块位移 / 与夹爪接触，SIM_WATCH=1 开启）
│   ├── view_live.py           实时窗口看 3D 定位效果（可拖动旋转；--play 动态掉落演示）
│   ├── egl_patch.py           WSL 无显卡时的 Mesa 软件渲染补丁
│   ├── scripts/               env.sh / open.sh / pick_live.sh / view_live.sh
│   └── assets/franka_emika_panda/   机械臂与场景模型（MuJoCo Menagerie）
├── eval/                      ===== 板块 A 的评测 =====
│   ├── eval.py                评测脚本（跑一遍出全部指标）
│   ├── eval_3d.py             板块 B 的 3D 定位评测（depth 反投影 vs 平面假设，带 PASS/FAIL 验收）
│   ├── view_3d.py             把 3D 定位的效果画出来（四联图 PNG + 旋转 GIF，写 outputs/）
│   ├── label_tool.py          标注工具（Gradio :7861）
│   ├── labels.json            真值（每张图的框，或 "expect": "none"）
│   ├── images/                测试图 12 张
│   ├── results*.csv           历史基线明细（results.csv 为最近一次评测输出；results_3d.csv 为 3D 定位明细）
├── tests/
│   ├── test_geometry.py       相机几何 + 深度标定的纯 numpy 单测（11 例，无需 MuJoCo）
│   ├── test_grasp_pose.py     6-DoF 抓取位姿 + yaw + 姿态插值的纯 numpy 单测（16 例）
│   ├── test_collision_watch.py 擦碰监测逻辑的纯 numpy 单测（7 例）
│   ├── test_drop.py           搬运途中「方块从夹爪滑落」监测的纯逻辑单测（2 例）
│   ├── test_stack.py          叠放任务换算 + 叠放落点高度的 mock 单测（11 例）
│   ├── test_session.py        会话记忆 + 连续指令 + 多句主循环的 mock 单测（10 例）
│   ├── test_zones.py          桌角区域（红/蓝区域）解析、排落点、视野覆盖与检测高度的 mock 单测（15 例）
│   ├── test_grip.py           抓取力度/摩擦/抓取高度/放置高度的纯逻辑单测（5 例）
│   ├── test_motion.py         大范围移动关节空间规划 + 关节插值 + 姿态/限速校验 + 逐帧 IK 限幅的 mock 单测（13 例）
│   └── test_vision_agent.py   单次调用 VisionAgent 的小脚本
├── docs/figures/              README 引用的结果图（3D 定位效果图）
├── outputs/                   运行生成物（look.png、look3d_*.png/gif 等，已忽略）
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
| 板块 A | 无需 GPU，**只要有 `DEEPSEEK_API_KEY`**（不 import torch） |
| 板块 B · 仿真 | 需要 `mujoco`（`pip install mujoco`），WSL 下用 Mesa EGL 离屏渲染 |

依赖说明：`requirements-core.txt` 是核心依赖（fastapi、celery、redis、gradio、matplotlib、pillow、numpy、requests、mujoco 等）；`requirements.txt` 是历史环境的完整快照，换机器建议按自己的环境重新 `pip freeze`。

### 4.2 配置 `.env`

```bash
git clone https://github.com/Gong-SY1121/vla-backend.git
cd vla-backend
cp .env.example .env
# 编辑 .env，至少填上 DEEPSEEK_API_KEY
```

| 变量 | 作用 | 默认 |
|---|---|---|
| `DEEPSEEK_API_KEY` | 板块 A 视觉大脑 + 板块 B 决策大脑的 Key（必填） | 空 |
| `VLM_MODEL` | 板块 A 用的云端模型名 | `deepseek-flash` |
| `VLM_TIMEOUT` | 云端请求超时（秒） | `60` |
| `API_PORT` / `FRONTEND_PORT` | 后端 / 前端端口 | `8000` / `7860` |
| `REDIS_URL` | Redis 地址 | `redis://localhost:6379/0` |
| `SIM_BRAIN` | 仿真大脑：`auto` / `cloud` / `rule` | `auto` |
| `SIM_USE_GPU` / `SIM_WINDOW` | 仿真是否用 GPU / 是否弹窗 | `0` / `1` |

`.env` 已在 `.gitignore` 中，不会被提交。用 WSL 里的 `nano .env` 编辑，避免 Windows 编辑器把换行写成 CRLF。

### 4.3 启动

```bash
conda activate vla-backend      # 你的虚拟环境
bash scripts/start.sh
```

脚本按顺序起 Redis → Celery → FastAPI → Gradio，日志写在 `data/logs/`。
板块 A 走云端，**几秒就绪**，看到这行就可以操作了：

```bash
grep "云端视觉模型" data/logs/worker.log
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
python eval/eval.py                  # 正常评一遍（走云端 DeepSeek，需 DEEPSEEK_API_KEY）
python eval/eval.py --repeat 3       # 每张图跑 3 次，额外给出稳定性 σ
python eval/eval.py --mock           # 不调用模型，用假数据验证统计逻辑本身
python eval/eval.py --limit 3        # 只测前 3 张，试水
python eval/eval.py --repeat 3 --out eval/results_cloud_v1.csv   # 另存一份基线，不覆盖 results.csv
```

跑完打印汇总，明细默认写进 `eval/results.csv`（会覆盖旧结果）；**建基线时用 `--out` 另存**，例如 `eval/results_cloud_v1.csv`（当前云端基线）和历史的 `results_v2_bbox.csv`、`results_v3_refuse.csv` 都靠这个方式留档。标注新图用 `python eval/label_tool.py`，浏览器开 `http://127.0.0.1:7861`。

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

同一条样本跑多次会额外给出坐标标准差 σ。本地后端曾用 `do_sample=False` 把 σ 压到 0；现在走云端 `temperature=0`，**不保证逐字一致**，σ 略大于 0 属于正常现象，但 σ 过大说明答案不稳定。

### 历史基线：三版演进（本地 Qwen3-VL-2B，本地后端已移除）

| 版本 | 改了什么 | 精确命中 | 合格命中 | 平均偏差 | 幻觉 |
| -- | ----------------- | --------- | ----- | ------ | ------- |
| v1 | 输出单个点 `(x, y)` | 27.3% | 54.5% | 212 px | 3/3 |
| v2 | **输出 bbox，服务端取框中心** | **81.8%** | 100% | 73 px | 3/3 |
| v3 | **加 `none` 拒识出口** | 81.8% | 90.9% | 62 px | **0/3** |

v3 的合格命中从 100% 掉到 90.9%，是因为 `10_desk_earphones.jpg` 被模型弃权了 —— 它在 v2 里本来就偏 177 px（最差的一张），不算退步。明细分别存档在 `eval/results_v2_bbox.csv`、`eval/results_v3_refuse.csv`。

> ⚠️ 上面这组数字来自**本地 2B 模型**，用于说明「点 → bbox → 拒识出口」这三次接口改动带来的效果。当前代码只保留云端 DeepSeek，复现它需要切到移除本地模型前的快照提交 `1af30a3`。
> 云端 `deepseek-flash` 的基线已重跑并存档在 `eval/results_cloud_v1.csv`（精确命中 93.9%、合格命中 100%、平均偏差 60 px、幻觉 0/3、耗时 1.96 s，见开头「核心指标」）。

### 3D 定位评测（板块 B，仿真，2026-12-30）

```bash
source sim/scripts/env.sh
python eval/eval_3d.py      # 三场景 new vs old + PASS/FAIL 验收，明细写 eval/results_3d.csv，退出码 0/1
python eval/view_3d.py --scene B --gif   # 出效果图：outputs/look3d_B.png + 旋转 GIF（只跑图可省略 --gif）
```

**交互式查看**（在 MuJoCo 实时窗口里自己拖着看）：

```bash
bash sim/scripts/view_live.sh                  # 默认场景 B：红悬空 60mm、蓝悬空 120mm（静态）
bash sim/scripts/view_live.sh --play           # 动态：方块受重力掉到桌上（慢动作），绿点跟随，循环重演
bash sim/scripts/view_live.sh --scene A        # 全部在桌面（对照）
bash sim/scripts/view_live.sh --lift red=0.10  # 自定义抬高（米）
# 或者先 source sim/scripts/env.sh，再 python sim/view_live.py [同上参数]
```

窗口里每个方块顶上叠三种标记：**白圆盘** = 深度反投影检出（new）、**橙小球** = 旧方法（平面假设）以为的位置、**绿小点** = 真值（方块中心投影到顶面）。左键拖动旋转、右键平移、滚轮缩放；终端同时打印每块的 new / old 误差表。说明：只在 WSL 终端手动运行（网页/后端触发弹窗会崩 WSLg，见 `pick_live.py`）；静态模式下别点窗口上的 ▶ 运行，否则悬空方块会掉下来。

`--play` 动态演示每轮循环四步：静止 1.6 s（看清标记）→ 开重力、慢动作（每帧 4 个 2 ms 物理步）让方块真的掉到桌上弹几下 → 方块停稳后停 0.8 s → 复位并重新拍一帧重新检测，再回到第一步。掉落过程中**白盘 / 橙球固定在拍照帧的位置**，**绿点每帧贴着当前方块顶面走**——一眼看清「3D 检测只在拍照那一瞬成立、但用的是真实深度而不是平面假设」。想看机械臂真的去抓，用 `bash sim/scripts/pick_live.sh`（动态抓取，抓取目标 x/y/z 也来自 `look.detect` 的 3D 检测）。

老方法（`old`）= 像素射线打到固定平面 `z=0.044`、高度写死 `0.022`；新方法（`new`）= 每个像素按自己的深度反投影，取顶面点云计算 3D 中心。每场景 6 个方块全部测，单位为毫米：

| 场景 | 新：平均 / 最大 3D 误差 | 旧：平均 / 最大 3D 误差 | 新：最大 \|dz\| |
|---|---|---|---|
| A 桌面·俯视 | **0.4 / 0.8** | 0.4 / 0.8 | 0.0 |
| B 抬高·俯视（红 +60mm、蓝 +120mm） | **0.5 / 1.0** | 30.6 / 122.1 | 0.0 |
| C 抬高·倾斜（elevation −70°） | **0.9 / 1.3** | 34.6 / 138.8 | 0.0 |

读法：A 场景两种方法一样——方块本来就贴在平面上，平面假设恰好成立；B 场景旧方法 `|dz|` 直接错 60 / 120mm，xy 也被带偏 22mm；C 场景换成斜视相机，旧方法 xy 偏到 69mm。新方法 3 个场景共 18 次测量全部在 **1.3mm 以内**，高度误差全为 0。深度自检同一次运行给出 `scale=1.0000`（MuJoCo 4.1.0 的深度就是米）、桌面残差 rms 0.07mm、`ok=True`。验收门槛写在 `eval_3d.py`：6/6 识别、平均 ≤5mm、最大 ≤10mm、`|dz|` ≤2mm，不达标退出码为 1。

**效果图**（`eval/view_3d.py`，场景 B：红 +60mm、蓝 +120mm；`◯` 新方法、`△` 旧方法、`×` 真值）：

![3D 定位效果图（场景 B）](docs/figures/look3d_B.png)

四联图读法：(a) 相机 RGB 叠检测结果；(b) 每个像素反投影后的**世界系高度**（桌子 0，方块顶面 0.044 / 0.104 / 0.164 m——被抬高的两块直接"长"出来）；(c) 世界系 3D 点云，灰三角是旧方法会放的位置，虚线表示它到真值差了 60 / 120mm；(d) 每块 3D 误差柱状图。倾斜相机（场景 C）的同款图见 `docs/figures/look3d_C.png`。

### 6-DoF 抓取位姿（板块 B，`sim/grasp_pose.py`）

从「能看见 3D」到「能据此去抓 3D 里的东西」。`grasp_pose.py` 从 `look.detect_verbose` 给出的顶面点云里再算两件事：

- **yaw（水平朝向角）**：用**最小外接矩形**——在 [0°, 90°) 扫方向角 θ，把顶面点云转到以 θ 为轴的坐标里算轴对齐外接矩形面积，面积最小时的 θ 就是方块一条边的方向；正方形 90° 对称，角度归一化到 (−45°, 45°]。可靠性看面积比（最小/最大）：正方形 ≈ 0.5（<0.85 判可靠），圆形 ≈ 1（不可靠 → yaw 退回 0）。
  踩过的坑：最早用 PCA 主成分方向估 yaw——**真实顶面点云是均匀填充的 44×44mm 正方形，协方差矩阵各向同性（两个特征值相等）**，PCA 主方向完全由噪声决定（实测 0/15/30/45° 全估错）；换成最小外接矩形后 4 组全对（误差 <1°）。
- **6-DoF 抓取位姿 (pos, R_des)**：`pos` 是夹爪捏合中心（物体 3D 中心），`R_des` 的列依次是 palm 的 x / y / z 轴在世界系的分量——第 3 列指尖方向固定朝下 `(0,0,-1)`，第 2 列两指开合方向 `(-sin yaw, cos yaw, 0)`，第 1 列正交补。yaw=0 时恰好等于 `pick_live.R_DES`，所以任意 yaw 的姿态都只是 `R_DES` 绕 z 转一个角（姿态插值走最短弧，不会凭空多转 180°）。默认场景的方块带 20°~45° 的 yaw（见下），因此每次抓取都能看到夹爪转向对齐。与 `pick_live.pinch` / `solve_ik` 的姿态误差约定完全一致。

`pick_live.py` 接入后：拍照检测出方块 → `grasp_pose.from_detection` 算出每块的 `(pos, R_des)` → `make_phases` 用这套位姿替代原来的「x/y + 写死 z 经验值」（抓取点改为方块中心 + 2mm，让指尖垫夹在方块高度正中），`solve_ik` 新增 `R_des` 参数按目标姿态抓。夹爪的指尖仍朝下，但**两指开合方向会跟着方块朝向转**。

**抓取力度与防滑（`pick_live.py` + 场景方块）**：
- **夹爪力度**：`K_GRIP` 从 10 提到 20。夹爪腱长度伺服刚度 = `100*K_GRIP`，夹 44mm 方块时单指法向力从 ~10N 提到 ~20N，两指合计 ~41N（方块仅 ~0.83N）；仍可在启动时用 `SIM_GRIP=30` 临时再调大，不必改代码；
- **摩擦**：两个场景里 6 块方块都加 `friction="2.0 0.02 0.001"`、`condim="4"`——滑动摩擦系数 1.0→2.0，并开启扭转摩擦（系数 0.02），手腕带着方块高空转向时不易在指间打滑/打转；
- **抓取高度**：`GRASP_DZ` 从 8mm 降到 2mm，指尖垫夹在方块高度正中（上下对称、整块垫面接触），不再只夹上半边产生下坠/翻转力矩；
- **放置高度修正**：落点 `drop` 统一表示「方块中心应到的位置」，`下降放置` 的捏合中心 = `drop + GRASP_DZ`。旧版桌面落点把捏合中心直接降到 0.022，手里的方块会比桌面低 8mm、被桌面顶回去（松爪时容易滑脱）；现在方块底面正好落到 z=0。

**大范围移动改关节空间规划（`pick_live.py`，治「空中掉块 / 抓偏」的根因）**：
- **根因**：旧版「伸向方块上方」「平移搬运」这两段大范围移动，每一帧都拿上一帧的关节角当种子做一次局部 IK。路线经过机械臂底座身后（远端桌角 x<0）或底座附近时，很容易卡在关节限位/奇异位：姿态误差能到 90° 以上、关节指令一帧跳好几弧度。手里夹着的方块会被猛甩出去；即使没掉，下降时夹爪也是歪着/偏着去夹，看起来像「没抓到方块中心」。
- **规划**：这两段改成 `jmove` 阶段。先用多组种子（当前姿态 / 腰部转向目标 / 腰转+手腕反转 / 加噪 / 随机；窄解区里固定种子不中时再补抽随机种子直到凑够候选）求 IK，过滤贴死关节限位的解（余量 0.01 rad）、按离当前关节角从近到远排序（先收集全部种子再排序，不再边收边截）；候选要过三关——①「紧接着的垂直下降/下降放置能连续试跑跟踪（单帧关节变化 ≤0.15 rad）」②「关节插值路径上手掌姿态偏离『起点→目标姿态插值』≤35°（`ORIENT_MAX_DEV`）」③「路径上捏合点最低 ≥0.10 m（手里的方块不蹭桌面方块）」。
  - 为什么加 ②：两个关节角直接线性插值，7 个关节一起动，中途手掌可能歪着走甚至原地转一大圈（旧规划在「抬到 30° 抓 → 摆到远端桌角」这类搬运里选到过中途偏 180°、手腕转了 330° 的解——手里夹着方块时这等于把方块拧一圈）。现在这种候选会被跳过，优先选姿态平稳的。
- **执行**：直接在关节空间从当前关节角余弦插值到规划解，彻底不再逐帧 IK；时长按三个峰值限速自动拉长——单关节 1.5 rad/s、捏合点线速度 0.5 m/s（`JMOVE_V_MAX`）、手掌角速度 1.6 rad/s（`JMOVE_W_MAX`）。搬着方块平移不再快到 0.8 m/s、手腕也不再甩转。终端会打印 `[规划] 关节空间移动：最大关节变化 … rad，用时 … s，路径最低捏合高度 … m，姿态最大偏离 …°`。
- **近底座兜底**：水平半径 <~0.25 m 的落点（如默认任务里的 (0.21, ±0.10)）在常规高空预位 0.22 m 处几乎折叠到肘部限位，垂直下降会穿过关节限位造成的「走不通区」，试跑必然失败。这时自动改用低空预位 `LOW_APPROACH_Z=0.12 m` 再规划（0.12 m 时手中方块底面仍比桌面方块顶面高约 5 cm），终端打印 `[规划] 常规预位 z=… 下不去，改用低空预位 z=0.12 m`。
- **逐帧 IK 限幅兜底**：垂直下降/抬起/放置这些短直线段仍保留逐帧 IK 跟踪笛卡尔直线，但单帧关节指令变化限幅 `MOVE_MAX_STEP=0.35 rad`；万一某个解在奇异位跳变，就把这一帧的指令截断并打印 `[保护] 逐帧 IK 解跳变超过 0.35 rad，已限幅（阶段：…）`，不会让机械臂一帧甩出去几弧度。
- **回放验证**（纯 numpy 复刻 Panda 运动学驱动真实 `run_loop`，无接触模拟）：蓝区 6 块（真实搬运顺序 red→yellow→green→cyan→blue→purple）、默认 3 块、红色叠蓝色等场景，关节最大单步跳变 ≤0.01 rad（旧版可达数弧度），抓取/放置对位误差 ≤0.05 mm、姿态误差 0.00°；6 块搬运全程 92 s（比旧版慢 ~30 s，换来搬运更平稳）。

**防擦碰（A 姿态插值 + B 高位转姿态）**：
- **A**：`move` 阶段同步对位置和姿态插值——进入阶段时快照当前姿态 `R0`，用 `grasp_pose.slerp_rotation(R0, R_des, s)`（四元数 slerp，走最短弧）平滑过渡，不再在阶段切换瞬间把姿态目标直接跳成 `R_pick`、让手腕原地甩转扫到旁边的方块。
- **B**：抓取前先升到高空安全高度 `SAFE_H = 0.20m`（`伸向 <颜色> 上方（高空转向）`），**姿态转向只在 0.20m 高空完成**，再 `垂直下降`（1.4s）到抓取点；搬运/放下同样在 0.20m 高度水平移动。阶段间水平移动时夹爪与桌面方块始终保持 ≥0.15m 间隙。
- **擦碰监测**：`SIM_WATCH=1` 开启（`collision_watch.py`），每帧检查「非当前搬运目标的方块单帧位移 > 3mm」和「与夹爪/手臂 geom 接触」，结束时打印汇总；阈值可用 `SIM_WATCH_MM` 调。
- **掉落监测**：夹着方块做「抬起 / 平移搬运 / 下降放置」时，每帧对比被夹方块实际位置和捏合点：方块中心比预期低 >22mm 或水平偏离 >35mm 就打印 `[掉落] <颜色> 方块在阶段「…」从夹爪滑落：方块 z=…、捏合点 z=…、垂直差/水平差、指尖开口…`（每块只报一次）。注意它只报当前任务目标方块；如果是别的方块被碰掉，看 `SIM_WATCH=1` 的汇总。
- **滑移预警**：悬空搬运的「抬起 / 平移搬运」阶段，方块相对捏合点下沉 >4mm 或侧偏 >6mm（还没到掉落阈值）就先打印 `[滑移] <颜色> 方块在阶段「…」相对夹爪滑了：(下移 … mm, 侧偏 … mm)，手掌倾斜 …°，指尖开口 … mm`——用来区分「指尖被撑开/松了」（开口明显变大）还是「方块在指间滑了」（开口不变）。

**默认场景就带旋转角度**：`my_scene.xml` 六块方块各自绕 z 轴转了一个 yaw——red 30° / blue 20° / green 45° / cyan −20° / purple 35° / yellow 0°（`my_scene_yaw.xml` 保留为内容相同的兼容别名）。所以直接跑默认场景就能看到夹爪两指跟着方块转角走：

```bash
bash sim/scripts/pick_live.sh
# 终端会打印每块 抓取位姿 pos 与 yaw，夹爪两指会跟着方块角度转去抓

# 带擦碰监测跑（结束时看 [擦碰监测] 通过/发现）
SIM_WATCH=1 bash sim/scripts/pick_live.sh
python tests/test_grasp_pose.py     # 16 个纯 numpy 用例（yaw + 姿态 + slerp 插值）
python tests/test_collision_watch.py # 7 个纯 numpy 用例（擦碰监测逻辑）
python tests/test_grip.py           # 5 个逻辑用例（夹持力余量、方块摩擦/扭转摩擦、抓取居中、放置高度）
python tests/test_motion.py         # 13 个 mock 单测（jmove 划分、种子/补抽、规划打分、姿态偏离、低空预位兜底、时长限速、IK 限幅）
```

### 叠放（单层，「红色放到蓝色上面」）

`brain.py` 现在支持第三种落点写法 `{"pick":"red","on":"blue"}`（模型输出）与规则版叠放词（`上面/上方/顶上/叠在…`）：

- **落点**：x/y 取底下方块中心（正上方对中，不走「离障碍 9cm」的推开逻辑），z 由 `stack_drop()` 算出：
  `z = 蓝块中心 z + 方块高(0.044) + 余量 STACK_CLEAR(0.004) = 0.070`（这是被搬**方块中心**应停的高度；`下降放置` 时捏合中心 = `0.070 + GRASP_DZ(0.002) = 0.072`）。
  含义是松爪瞬间被夹方块底面比蓝块顶面高 4mm，避免先顶到蓝块；松爪后自由落 4mm 落稳。
- **约束（防误操作）**：只支持单层叠放——被当作底座的方块不会同时被搬走，同一底座最多叠一块，不能叠自己，底座没识别到就跳过；规则版优先识别叠放词、且不会再把底座方块一起搬走（旧规则版会把「红色」和「蓝色」都搬到随机空位）。
- **动作**：仍然沿用现有阶段——高空 `SAFE_H=0.20` 平移（叠放时最高点约 0.270m，不碰桌上的块）→ `下降放置` 到 0.072（方块中心 0.070）→ `松爪` → `把手抬开`。

```bash
# 终端会打印：搬 red → 放到 (x, y)，落点高度 z=0.070（叠放，方块中心）
bash sim/scripts/pick_live.sh "把红色方块放到蓝色方块上面"
SIM_WATCH=1 bash sim/scripts/pick_live.sh "把红色方块放到蓝色方块上面"   # 看有没有把蓝块碰动
python tests/test_stack.py            # 11 个 mock 单测（落点几何、规则版、非法叠放跳过、阶段高度）
```

没有 `DEEPSEEK_API_KEY` 时自动走规则版；配了 Key 则走云端 prompt 新增的 C 写法 `{"pick":"red","on":"blue"}`。

### 桌角区域（红色区域 / 蓝色区域）

`my_scene.xml` 在桌子**远端两个角**各贴了一块薄色板（只做标记、不参与碰撞）：画面里**红色在左上角、蓝色在右上角**（靠近机械臂底座那一侧的两个角）：

- `zone_red`：x −0.37~−0.11，y −0.62~−0.34（左上角）；`zone_blue`：x −0.37~−0.11，y 0.34~0.62（右上角）；两块区域的外侧边框紧贴桌子边框（远端 x=−0.37、左右边 y=±0.62），占满远端桌角；
- 为了搬进远端桌角后下一句还能拍到方块，俯视相机 `look.LOOK_CAM` 改成 `lookat=(0.08, 0, 0.02)`、`distance=1.62`（竖直覆盖 ±0.67m），`look.WORK_X/Y` 扩到覆盖整张桌面 `(-0.38, 0.47) / (-0.63, 0.63)`；区域色板仍靠 `ZONE_Z_MAX` 高度门槛和方块区分；
- 6 块方块都移到桌面中间（y 在 ±0.17 内），避免压住区域；每块区域 0.26×0.28m，按 0.055m 网格留 8mm 边距可排出 4×5 = 20 个落点，放 6 块方块绰绰有余（方块离桌边至少 8mm，不会探出桌外）；
- **同色干扰**：区域和红/蓝方块同色，所以 `look.detect_verbose` 加了高度门槛 `ZONE_Z_MAX = 0.012m`（色板顶面 ≈1.2mm、方块顶面 44mm），同色色板不会被当成方块，放进区域里的方块照样能检测；
- **大脑**：`look.zones_from_model()` 从模型里读 `zone_<颜色>` 的区域范围；`brain` 支持模型写法 `{"pick":"red","zone":"blue"}` / `{"pick":"all","zone":"blue"}`，以及规则版说法「放到蓝色区域 / 红色区域 / 红区 / blue zone」。区域里按 0.055m 网格自动排出落点（方块整体在区域内、互不重叠），会避开区域里不会被搬走的方块；已经在区域里的方块直接跳过；
- `MAX_TASKS` 从 3 提高到 6（「所有方块」＝6 块都搬）。

```bash
bash sim/scripts/pick_live.sh "把所有方块放到蓝色区域"
bash sim/scripts/pick_live.sh "把红色方块放到蓝色区域；把蓝色方块放到红色区域"
python tests/test_zones.py    # 15 个 mock 单测（区域解析、4×5 排布、紧贴桌边、容量/占用、规则版中英文、不破坏叠放/方位、相机视野覆盖）
```

### 会话记忆与连续指令（`sim/sim_memory.py`）

以前一次运行只处理一句指令；现在支持**做完一句接着做下一句**，并且有一套轻量「记忆」：

- **连续指令（队列）**：多个参数各算一句，或单句里用 `；` / `;` 拆开；每句开始都会**重新拍照识别**（上一句搬走/叠高的方块位置自动更新），不沿用旧坐标。
  ```bash
  bash sim/scripts/pick_live.sh "把红色方块放到蓝色方块旁边；把黄色方块放到红色左边"
  bash sim/scripts/pick_live.sh "把红色放到蓝色旁边" "把黄色放到红色左边"   # 效果一样
  ```
- **会话模式（一句一句接着输入）**：加 `--session`（或 `SIM_SESSION=1`），每句做完后停在等待状态，在**终端直接输入下一句**回车即可继续；也可以把文字写进 `outputs/next_instruction.txt`（便于脚本/网页往运行中的会话投喂指令），输入 `quit` 结束。等待期间窗口保持刷新不卡死。
  ```bash
  bash sim/scripts/pick_live.sh --session "把红色方块放到蓝色方块旁边"
  ```
- **记忆内容**（持久化到 `data/logs/sim_memory.json`，已 gitignore）：
  - 最近 12 条指令记录：原文、来源（云端/规则）、搬了哪些方块、落点、是否成功；
  - 上一次拍照看到的各方块 3D 位置；
  - 上一句实际搬过的方块颜色 → 用于理解指代词：**「把它放到绿色方块旁边」** 会按上一句搬过的 red 解析成「把红色…」；英文 `put it next to blue` 同理；
  - 云端大脑的 prompt 会附带最近 2 句历史作为上下文，但明确注明「方块当前位置一律以本次照片为准」（记忆不替代重新感知）。
- 连续模式下某一句**没得到可执行任务就跳过**，不会像单句模式那样回退到写死的默认任务表（避免重复搬旧任务）。

```bash
python tests/test_session.py   # 10 个纯逻辑用例（拆分指令、记忆读写/容错、代词解析、上下文、多句循环、收件箱）
```

---

## 6. 设计要点（踩过的坑）

每条都对应一次真实的失败，后来者最容易改错的地方：

1. **坐标是 0~1000 的相对值**，不是像素。换算是 `x / 1000 * 原图宽`。所以 `1024.0` 这个输出值，对应 2048 宽图的 500/1000 处。
2. **采样参数要关掉随机性**。本地后端曾用 `do_sample=False`（不关时同一张图每次结果都不同）；现在云端用 `temperature=0` + 关闭 DeepSeek 的 `thinking`，但云端仍不保证逐字复现。
3. **prompt 里的示例坐标会被照抄**。所以「下面只是格式示意……不要照抄」不能删。曾经模型遇到不会的图就吐示例值。
4. **prompt 里不能出现「图像正中心是 {x:500, y:500}」**。本意是讲坐标系，实际是给了模型一个「不会答就填这个」的默认答案——当时 5 张图全部输出 `(500,500)`，占了 45% 的样本。
5. **让模型输出 bbox，而不是一个点**，是精度提升最大的改动。框带范围信息，模型没法用「中心 = 500」糊弄；中心在服务端算 `(x1+x2)/2`，**对外接口不变**，前端和下游一个字节都不用改。
6. **`none` 出口必须有**。原契约里 x/y 必填，模型没有「拒绝」这个选项，因此无目标图 100% 编坐标。加了出口后幻觉 3/3 → 0/3。
7. **拒识不是失败**。指令有歧义时它会弃权：图里有充电盒和耳机，说「找到耳机」它说没有，说「找到白色耳机充电盒」就精确命中。这是设计行为，不是 bug。
8. **模型输出要防御式解析**（`app/utils.py`）：先正则抠 JSON、查 `action` 白名单、要求 bbox 是 0~1000 的 4 个数字且 `x1<x2`、`y1<y2`，还拒绝宽高 < 5 的「退化框」。解析失败返回 `PARSE_ERROR:原因`，上层分 `parse_error` / `image_error` 记录。
9. **云端失败不静默降级（板块 A）**。板块 A 只走云端，请求失败直接报错、记失败信封，不会偷偷换一个模型继续答——否则指标就混了，也没法发现问题。板块 B 有规则兜底，但会把来源明确标成「规则版」。
10. **前端超时不判失败**。等 60 秒还在算就提示「任务仍在后台」，而不是报错。
11. **`server_name` 必须写 IP**，不能写主机名，否则启动时报 `gaierror`；读 `.env` 要 `tr -d '\r'`，Windows 编辑器存成 CRLF 会让 `FRONTEND_HOST="127.0.0.1\r"` 直接启动失败。
12. **画完图要 `plt.close(fig)`**，否则 matplotlib 的全局列表会一直攒着，每跑一次泄漏一张图。
13. **仿真必须隔离在子进程里**。网页触发时用 `subprocess.Popen(..., start_new_session=True)`，停止用 `killpg` 杀整个进程组；子进程里的仿真大脑只走云端或规则，不加载本地视觉模型（历史上在 WSL 上把整个会话带崩过）。
14. **MuJoCo 的 `scene.camera[0]` 是双目里的左眼**。离屏单目渲染用的是左右眼平均（`mjv_averageCamera`）；默认 `ipd=0.068m`，只取 `camera[0]` 会让相机沿 right 偏 34mm——在 1.15m 俯视、f≈579px 下就是 17.5px 的系统偏移。旧代码里 `U0_SHIFT = 0.0375*H` 手工偏移抵的正是它。现在相机位姿取 `camera[0]`/`camera[1]` 平均（`depth.mono_camera_pose`），并在 `look.shoot()` 用自由相机公式 `pos = lookat - distance*forward` 自检，偏差 >1mm 就告警。

---

## 7. 已知限制

- **只走云端 DeepSeek**：断网、Key 失效或额度不足时板块 A 不可用；云端基线（`eval/results_cloud_v1.csv`）只代表 `deepseek-flash` 在 2026-12-30 这一次的表现，模型版本或接口变更后需重跑。
- **评测集只有 12 张图**。比例每变 1 条就是 3 个百分点，所以「93.9% → 95%」这种量级的差异，这个样本量分不出来；且云端基线中心化率 45.5%，需要在更大样本上分区验证。
- **只支持单目标**，输出一个点，不给候选。
- **板块 B 已升到 3D，但用的是仿真深度**：`sim/look.py` 用 MuJoCo 渲染的深度把方块定位到 3D（3 场景平均误差 <1mm、最大 1.3mm，见第 5 节「3D 定位评测」），但板块 A 的图片 grounding **仍只输出 2D 像素坐标**，没有真实相机的深度/内参与手眼标定，不能直接驱动真实机械臂。
- **极小 / 低对比度物体不可靠**：白色物体放白桌上容易被拒识。
- **solo 池下 `task_soft_time_limit` 不生效**，超时护栏是云端请求的 `VLM_TIMEOUT` 与前端「超时不判失败」。
- **板块 B 只在仿真里**：动作是手写的阻尼最小二乘 IK 时序（不是模型输出的动作），尚未做 Sim-to-Real。
- **叠放只支持单层、一台在桌面上的底座**：不支持把两块叠起来后再往第三块上叠、不支持叠到会被搬走的方块上；被搬方块放下时的对位余量靠 `STACK_CLEAR=4mm` 与 `GRASP_DZ=2mm` 的经验值，底座若被碰歪或方块在夹爪里滑动，堆叠可能不稳（用 `SIM_WATCH=1` 可看到底座是否被推动）。
- **夹爪力度/摩擦仍是仿真经验值**：默认 `K_GRIP=20`（夹 44mm 方块时两指合计约 41N）、方块滑动摩擦 2.0、扭转摩擦 0.02，搬 44mm 轻方块足够；若换更重/更滑的物体或更快动作仍掉块，可先用 `SIM_GRIP=30` 调大夹持力，再考虑加软指垫或力控。
- **运动学死区**：台面正中靠底座的一小条（水平半径 <~0.25 m、贴近 y=0 或 x≈0.21,y≈±0.10）在手腕保持垂直向下时，垂直下降会碰到肘/腕关节限位造成的不可达带；已用低空预位自动兜底，但这是几何限制而非力度问题，更靠近底座的落点仍可能触发一次限幅保护。
- **桌角区域是固定两块（红/蓝）的网格排布**：每块区域 0.26×0.28m、按 0.055m 网格最多 20 个落点（4×5），不支持任意大小/位置的区域、也不支持「先叠高再放进区域」；区域内有不会被搬走的方块时可用格数会减少，放满会跳过剩余方块。

---

## 8. 后续方向

- **从「输出抓取点」到「输出动作」**：让 VLA 直接生成末端执行器位姿 / 轨迹，而不是只给一个像素点再交给手写剧本（已前进一步：抓取已从「x/y + 写死 z」升级为 3D 检测 + yaw 估出的 6-DoF 位姿；下一步是让模型直接输出位姿/轨迹，替换手写任务表）
- **深度 + 手眼标定 + 真机闭环**：把 `pick_live.py` 的执行层接到实机（或 ROS2），完成 Sim-to-Real
- **扩充评测集并做分区评测**：多目标、遮挡、杂乱桌面；按目标位置（中心 / 边缘）、物体尺寸、是否遮挡分层报告，再对比不同模型/提示词
- **多块/多层叠放与堆叠稳定性**：支持链式叠放、叠放前对齐检查与落点微调
- **用策略/学习替代手写状态机与 IK 剧本**
