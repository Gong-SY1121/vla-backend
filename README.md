# VLA 视觉抓取系统

把「一张图 + 一句中文指令」变成「一个抓取坐标」的异步推理服务。  
底层视觉模型默认走云端 DeepSeek（`deepseek-flash`，配 `DEEPSEEK_API_KEY` 即可），
也可以把 `.env` 里的 `VLM_BACKEND=local` 切回本地 Qwen3-VL-2B 的 4bit 量化版（不花钱、断网可用，但要吃显存）。

| 指标（自建 12 张图，33 条有目标样本） | 数值                |
| ---------------------- | ----------------- |
| 精确命中（偏差 < 100 px）      | **81.8%** (27/33) |
| 合格命中（偏差 < 200 px）      | **90.9%** (30/33) |
| 平均偏差                   | 62 px             |
| 幻觉（无目标图硬给坐标）           | **0/3**           |
| 误拒（有目标却说没有）            | 9.1% (3/33)       |
| 单次推理耗时                 | 3.35 s            |

---

## 1. 它做什么

**输入**：一张图片 + 一句指令

**输出**：

```json
{"action": "grasp", "x": 1027.1, "y": 1005.6}
```

或者，当图里确实没有用户要的物体时：

```json
{"action": "none"}
```

坐标是**原图像素**，原点在左上角，x 向右、y 向下。  
（模型内部输出 0~1000 的相对坐标，由 `vision_agent.py` 换算成像素。）

---

## 2. 架构：四个进程

```
 ┌──────────────┐   HTTP POST /api/vision_qa/submit
 │  Gradio 前端  │ ─────────────────────────────────┐
 │    :7860     │   （图片转 base64，一句话）         │
 └──────────────┘                                    ▼
        ▲ 每秒轮询 GET /result/{task_id}      ┌──────────────┐
        └──────────────────────────────────── │   FastAPI    │
                                              │    :8000     │
                                              └──────┬───────┘
                                                     │ .delay()
                                                     ▼
                                              ┌──────────────┐
                                              │    Redis     │
                                              │    :6379     │
                                              └──────┬───────┘
                                                     │ Worker 取任务
                                                     ▼
                                           ┌───────────────────┐
                                           │  Celery Worker    │
                                           │  (--pool=solo)    │
                                           │   Qwen3-VL-2B     │
                                           └───────────────────┘
```

为什么拆成这样，一句话说清每一段：

| 角色            | 为什么不能省                                      |
| ------------- | ------------------------------------------- |
| Redis         | 把"接单"和"干活"解耦。模型一次只算一张图，任务排队等着，不会把 HTTP 请求憋死 |
| Celery Worker | 模型放在这里，常驻显存。**绝不放在 API 进程里**，否则每个请求都要重新加载   |
| FastAPI       | 只做收发，不碰模型。收到就入队，立刻返回 task_id                |
| Gradio        | 纯粹的界面，不参与推理                                 |

**一条硬约束**：Celery Worker 必须用 `--pool=solo`。  
默认的 prefork 池会 fork 子进程，而 fork 会破坏 CUDA 上下文  
（报 `Cannot re-initialize CUDA in forked subprocess`）。  
代价是 solo 池不支持 `task_soft_time_limit`，`celery_app.py` 里那两行超时配置实际不生效——  
真正的护栏是 `max_new_tokens` 的上界，加前端"超时不判失败"。

---

## 3. 目录结构

```
vla-backend/
├── README.md
├── requirements.txt / requirements-core.txt
├── .env.example              # Key/路径这类运行时配置模板（复制成 .env 用）
├── scripts/
│   └── start.sh              一键启动四个进程（Redis → Celery → FastAPI → Gradio）
├── app/                      板块 A：视觉问答服务
│   ├── main.py               FastAPI 接口（原 app.py，submit / result）
│   ├── celery_app.py         Celery 配置（Redis broker、solo 池约束）
│   ├── tasks.py              异步任务：调模型 + 组织返回契约
│   ├── vision_agent.py       模型封装：加载 / prompt / 推理 / 坐标换算
│   ├── utils.py              JSON 清洗与校验（文件末尾带自测用例）
│   ├── config.py             统一配置（模型路径、端口、Redis 地址）
│   └── sim_router.py         板块 B 的后端桥接（/api/sim/* 三个接口）
├── web/                      网页与展示
│   └── frontend.py           Gradio 界面（A + B 两套界面）
├── sim/                      板块 B：MuJoCo 仿真
│   ├── brain.py              看照片 + 听指令 → 决定搬哪块、放哪
│   ├── look.py               离屏拍照 + 认方块位置
│   ├── pick_live.py          实时窗口执行搬运
│   ├── egl_patch.py          WSL 无显卡时的 Mesa 渲染补丁
│   ├── scripts/              env.sh / open.sh / pick_live.sh
│   └── assets/franka_emika_panda/   机械臂与场景模型
├── eval/                     板块 A 的评测
│   ├── eval.py               评测脚本（跑一遍出所有指标）
│   ├── label_tool.py         标注工具（Gradio :7861）
│   ├── labels.json           真值（每张图的框，或 "expect": "none"）
│   ├── images/               测试图 12 张
│   ├── results*.csv          评测明细
│   └── history/              历史存档，每改一次存一份
├── tests/                    零散测试脚本（test_vision_agent.py）
├── outputs/                  运行生成物（look.png 等）
└── data/                     运行数据（logs/、dump.rdb 等）
```

---

## 4. 环境要求

|        | 要求                                      |
| ------ | --------------------------------------- |
| 系统     | Linux / WSL2（Windows 原生也能跑，注意路径分隔符）     |
| Python | 3.10+                                   |
| GPU    | 8 GB 显存起步（本项目在 RTX 4060 Laptop 8GB 上验证） |
| Redis  | 本机 6379 端口                              |

主要依赖：`torch`、`transformers`、`accelerate`、`Pillow`、`fastapi`、`uvicorn`、  
`celery`、`redis`、`gradio`、`matplotlib`、`numpy`、`requests`，以及加载 AWQ 量化权重  
需要的 `autoawq`。

> 版本没有锁死：`transformers` 需要较新的版本才能识别 Qwen3-VL。  
> 换机器时，在你的工作环境里执行 `pip freeze > requirements.txt` 导出一份最稳。

**模型权重**：从 ModelScope / HuggingFace 下载 `Qwen3-VL-2B-Instruct-AWQ`（4bit 量化），  
放到 `app/config.py` 里 `MODEL_PATH` 指向的目录。那个目录里应该有 `config.json`、  
`*.safetensors`、tokenizer 相关的几个 json。

---

## 5. 启动

```bash
conda activate vla-backend      # 你的虚拟环境
cd /path/to/vla-backend    # 项目根目录
bash scripts/start.sh
```

脚本会按顺序起 Redis → Celery → FastAPI → Gradio，日志写进 `data/logs/`。  
**云端模式（默认）** 秒开，不用等，看到这行就可以去操作页面：

```
grep "云端大脑模式" data/logs/worker.log
```

**本地模式**（`.env` 里 `VLM_BACKEND=local`）要**等 30 秒左右**（Worker 在加载模型），
看到这行之后再操作：

```
grep -E "模型准备就绪|预热完成" data/logs/worker.log
```

然后浏览器打开 `http://127.0.0.1:7860`。

**手动启动**（想分别看日志时用，都在项目根目录下执行）：

```bash
redis-server                                          # 或用系统服务
celery -A app.celery_app worker --pool=solo -l info   # 终端 1
python -m app.main                                    # 终端 2
python -m web.frontend                                 # 终端 3
```

要改配置（模型路径、端口、Redis 地址），改 `app/config.py` 的默认值，  
或者临时用环境变量覆盖：`MODEL_PATH=/xxx/yyy bash scripts/start.sh`。  
也可以复制 `.env.example` 为 `.env`，把 `DEEPSEEK_API_KEY`、`VLM_BACKEND`、`MODEL_PATH` 等写进去（`start.sh` 会自动加载）。  
`VLM_BACKEND=cloud` 用云端 DeepSeek（默认，不占显存）；`VLM_BACKEND=local` 用本地 Qwen3-VL-2B。

---

## 6. 评测

```bash
python eval/eval.py --repeat 3     # 每张图跑 3 次，共 36 条
python eval/eval.py --mock         # 不加载模型，用假数据验证脚本本身
python eval/eval.py --limit 3      # 只测前 3 张，试水
```

跑完打印汇总，明细写进 `eval/results.csv`。  
**每次改完代码，先跑一遍评测，把 csv 改名存进 `eval/history/`，再决定要不要保留这次改动。**

### 指标含义

| 指标       | 怎么算                | 说明           |
| -------- | ------------------ | ------------ |
| 框内命中     | 预测点落在真值框里          | 阈值太松，只作参考    |
| **精确命中** | 到真值框中心的距离 < 100 px | **主指标**      |
| 合格命中     | 距离 < 200 px        | 勉强可用         |
| 平均偏差     | 距离的平均值             | 看整体偏移        |
| 中心化率     | 落在画面中心 150 px 内    | 太高说明模型在偷懒给中心 |
| 误拒       | 有目标却说 `none`       | 越低越好         |
| 正确拒识     | 无目标说 `none`        | 越高越好         |
| 幻觉       | 无目标却给坐标            | 越低越好         |

同一条样本跑多次，还会给出坐标的标准差 σ。**σ 不为 0 说明采样没关**，模型在随机猜。

### 三版基线的变化

| 版本 | 改了什么              | 精确命中      | 合格命中  | 平均偏差   | 幻觉      |
| -- | ----------------- | --------- | ----- | ------ | ------- |
| v1 | 输出单个点 `(x, y)`    | 27.3%     | 54.5% | 212 px | 3/3     |
| v2 | **输出 bbox，取框中心**  | **81.8%** | 100%  | 73 px  | 3/3     |
| v3 | **加 `none` 拒识出口** | 81.8%     | 90.9% | 62 px  | **0/3** |

v3 的合格命中从 100% 掉到 90.9%，是因为 `10_desk_earphones.jpg` 被模型弃权了。  
它在 v2 里本来就偏 177 px（最差的一张），所以不算退步。

### 怎么复现这张表

```bash
python eval/eval.py --repeat 3
```

期望看到：`精确命中 27/33 = 81.8%`、`正确拒识 3/3`、`幻觉 0/3`、`解析失败 0/36`、σ 全为 0。

---

## 7. 设计要点（踩过的坑）

接手时最容易改错的地方，每条都对应一次真实的失败：

1. **坐标是 0~1000 的相对值**，不是像素。  
   换算是 `x / 1000 * 原图宽`。所以 1024.0 这个输出值，对应 2048 宽图的 500/1000 处。
2. **`do_sample=False` 必须保留**。  
   不关采样时同一张图每次结果都不同，第一次评测就出现过"第 12 张图三次给三个不同坐标"。
3. **prompt 里的示例坐标会被照抄**。  
   所以那句"下面只是格式示意……不要照抄"不能删。曾经模型遇到不会的图就吐示例值。
4. **prompt 里不能出现"图像正中心是 {x:500, y:500}"**。  
   这句本意是讲坐标系，实际是给了模型一个"不知道怎么答就填这个"的默认答案。  
   当时 5 张图全部输出 (500,500)，占了 45% 的样本。
5. **让模型输出 bbox，而不是一个点**，是精度提升最大的改动。  
   框带范围信息，模型没法用"中心 = 500"糊弄过去。  
   中心在服务端算 `(x1+x2)/2`，**对外接口不变**，前端和下游一个字节都不用改。
6. **`none` 出口必须有**。  
   原 JSON 契约里 x/y 是必填，模型没有"拒绝"这个选项，所以无目标图 100% 编坐标。  
   加了这个出口后幻觉 3/3 → 0/3。
7. **拒识不是失败**。指令有歧义时它会弃权：图里有充电盒和耳机，  
   说"找到耳机"它说没有，说"找到白色耳机充电盒"它精确命中。  
   这是设计行为，不是 bug。
8. **前端超时不判失败**。等 60 秒还在算就提示"任务仍在后台"，而不是报错。
9. **`server_name` 必须写 IP**，不能写主机名，否则启动时报 `gaierror`。
10. **画完图要 `plt.close(fig)`**，否则 matplotlib 的全局列表会一直攒着，  
    每跑一次泄漏一张图。

---

## 8. 已知限制

- **测试集只有 12 张图**（33 条有目标样本）。比例变化 1 条就是 3 个百分点，  
  所以"从 81.8% 到 85%"这种量级的差异，这个样本量分不出来。
- **只支持单目标**，输出的是一个点，不给备选。
- **输出是 2D 像素坐标**，没有深度，也不能直接驱动真实机械臂  
  （还缺相机内参、手眼标定、逆运动学）。
- **极小 / 低对比度的物体不可靠**：白色物体放白桌上会被拒识。
- **solo 池下超时配置不生效**，只能靠 `max_new_tokens` 兜底。
- 模型只有 2B，遇到多目标歧义不会选，会直接说"没有"。
