# Sojourner

A from-scratch local coding agent (stdlib-only Python) plus a compliant LoRA/QLoRA SFT pipeline for
DeepSeek open-weight models. Small enough to train on a 6GB GTX 1060, clean enough to share.

一个从零实现的本地编程 Agent 框架，以及一套**合规**的 DeepSeek 开源模型 SFT / 蒸馏数据流水线。
项目包含可运行的 Agent、工具调用协议渲染器、手写 SFT 数据和训练脚本；在 GTX 1060 6GB 上
完成了真实训练，并跑通了「Sojourner 模型驱动 Sojourner Agent」的端到端闭环。

| 项目状态 | |
| --- | --- |
| 离线单测 | 39 项，全部通过（无需 API / GPU） |
| 许可证 | MIT（代码、SFT 数据、适配器权重） |
| 实测训练 | 1.5B 底座 + LoRA，GTX 1060 6GB，84 步 / 16.8 分钟 |
| 模型卡 | [MODEL_CARD.md](MODEL_CARD.md) |

## 特性

- **纯标准库 Agent 核心**：工具注册表、分层权限门、步数预算、上下文压缩、JSONL 轨迹记录、实时步骤输出。
- **多种后端**：任意 OpenAI 兼容端点（DeepSeek API、vLLM、Ollama……）或本地 fp16 Hugging Face 模型（默认贪心，可选 best-of-N 采样挑选有效工具调用）。
- **本地 OpenAI 兼容服务**：`sojourner serve` 在本机起 `/v1/chat/completions`，不联网、零平台 token、无限次调用，任何 OpenAI 客户端可直接接入。
- **真实的 SFT 流水线**：运行轨迹 → `{"messages": [...]}` 数据集 → LoRA/QLoRA 训练 → 合并权重。
- **DeepSeek 原生工具协议**：`native_format.py` 统一训练渲染与本地推理解析，绕开原版聊天模板的缺陷。
- **小而透明**：没有魔法依赖，README 里的每个命令都在本仓库实测过。

## 边界声明（请先读）

本项目**不包含、也不得使用**任何泄露、闭源或未授权的代码与模型输出（例如 2026 年 3 月外流的
Claude Code 源码）：

- 泄露的客户端源码不含任何模型的权重、logits 或训练语料，**无法用于蒸馏模型**；
- 它受版权保护，将其纳入训练集属于复制使用，并可能让模型复现源码片段；
- 因此本仓库的架构思路全部来自公开技术讨论，代码为独立实现（clean-room），训练语料只有自产的手写对话与自有任务。

## 安装

```bash
git clone <your-fork-or-repo-url>
cd sojourner

# Agent 核心：零依赖，仅需 Python >= 3.10
python -m pip install -e .

# 可选：训练与本地推理依赖（需要 CUDA 更佳）
python -m pip install -e ".[train]"
```

安装后可直接使用 `sojourner` 命令（或等价的 `python -m sojourner.cli`）。

## 快速开始

```bash
# 1) 离线自测：不需要 API、不需要 GPU
python -m unittest discover -s tests -v

# 2) 接入 DeepSeek API 或任意 OpenAI 兼容端点
export SOJOURNER_API_KEY=sk-...            # 或 DEEPSEEK_API_KEY
export SOJOURNER_MODEL=deepseek-chat       # 默认
export SOJOURNER_BASE_URL=https://api.deepseek.com/v1
sojourner run "create hello.py that prints hi and run it" --mode ask --workspace ./playground

# 3) 只用本地显卡跑训练好的 Sojourner 模型（见下文“训练”）
sojourner run "Create hello.py that prints 'hello from Sojourner' and run it." \
  --local-model checkpoints/sojourner-lora-merged --mode auto --workspace ./playground
```

模式说明：`readonly` 只读；`ask` 写文件与非常规 shell 命令逐条询问；`auto` 自动批准工作区内写操作和通过 denylist 的 shell。
运行时终端会逐步打印每一步的工具调用与返回，`--quiet` 可关闭。

> 权限层是策略层而非安全沙箱，真正的隔离需要容器或虚拟机。`auto` 模式会放行 denylist 之外的任意 shell 命令，请只在自己信任的工作区使用。

## 目录结构

```
sojourner/
├── sojourner/            # Agent 核心（纯标准库；local_hf 按需导入 torch）
│   ├── llm.py            #   OpenAI 兼容接口客户端（DeepSeek API / vLLM / Ollama 等）
│   ├── permissions.py    #   分层权限门：sandbox → denylist → allowlist → mode
│   ├── tools.py          #   工具注册表与内置工具
│   ├── agent.py          #   Agent 循环、步数预算、上下文压缩
│   ├── trace.py          #   轨迹记录与 SFT 导出
│   ├── native_format.py  #   DeepSeek 原生工具调用格式的渲染与解析
│   ├── local_hf.py       #   本地 HF 推理后端（fp16 单卡 / cpu，接 --local-model）
│   ├── serve.py          #   本地 OpenAI 兼容 HTTP 服务（stdlib，零平台 token）
│   └── cli.py            #   命令行入口
├── data/
│   ├── seed_tasks.jsonl  #   8 个自拟沙箱任务，用于采集轨迹和评测
│   ├── make_seed_sft.py  #   生成手写 SFT 数据（自产，无外部语料）
│   └── sft.jsonl         #   48 条 Sojourner 工具调用对话
│   └── selfplay_tasks.jsonl  # 6 个带自动校验的小题，用于自博弈数据采集
├── train/
│   ├── train_lora.py     # LoRA / QLoRA SFT 训练脚本（支持 --merge / --val-ratio / --assistant-only / 早停）
│   └── eval_agent.py     # 种子任务端到端评测（产物/命令检查，支持 --local-model）
│   └── self_play.py      # 本地模型做题 + 自动校验筛选（只保留通过轨迹的自博弈数据管线）
├── tests/                # 39 项离线单测（脚本化假模型，无需 API / GPU）
├── MODEL_CARD.md         # Sojourner-1.5B 模型卡
├── CONTRIBUTING.md       # 贡献指南
├── pyproject.toml        # 可安装包定义（core 零依赖，train 为可选依赖组）
└── LICENSE               # MIT
```

## 架构要点（对照公开设计思路的独立实现）

| 设计思路 | 本项目位置 |
| --- | --- |
| 每一层独立判断，任一层拒绝即中止 | `permissions.py`：`sandbox`（路径越界）→ `denylist`（破坏性命令硬拦）→ `allowlist`（只读命令放行）→ `mode`（readonly / ask / auto） |
| 能力以工具注册表暴露 | `tools.py`：`read_file`、`write_file`、`edit_file`、`list_dir`、`run_shell`、`finish` |
| 循环 + 步数上限 + 显式收尾 | `agent.py`：每一步记录 assistant 回复与工具结果，必须调用 `finish` 才算成功 |
| 上下文变长后压缩旧工具输出 | `agent.py::_compact` |
| 把运行过程沉淀为训练数据 | `trace.py`：每次运行写 JSONL 轨迹，成功运行可导出 `{"messages": [...]}` |

## 本地模型服务（零 token、无限使用）

训练好的权重（MIT）可以完全离线地在本机起一个 OpenAI 兼容服务，不调用任何外部 API、没有平台 token 与次数限制：

```bash
sojourner serve --local-model checkpoints/sojourner-lora-merged --port 8765
# 无 GPU 的机器可用 --device cpu（fp32，较慢但能跑）
```

另开终端或用任意 OpenAI 客户端（`openai` Python 包、Cline、Continue 等）指向 `http://127.0.0.1:8765/v1`：

```bash
curl http://127.0.0.1:8765/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model": "sojourner-1.5b", "messages": [{"role": "user", "content": "hi"}]}'
```

本机实测（v5 模型）：`GET /v1/models` 返回 200；`POST /v1/chat/completions` 返回标准 OpenAI 响应，
模型直接给出 `finish_reason: "tool_calls"` 与 `write_file` 参数：

```json
{"choices":[{"index":0,"message":{"role":"assistant","content":null,
  "tool_calls":[{"id":"call_1","type":"function",
    "function":{"name":"write_file","arguments":"{\"path\": \"hello.py\", \"content\": \"print('hi from local Sojourner');\\n\"}"}}]},
  "finish_reason":"tool_calls"}]}
```

- 端点：`GET /v1/models`、`GET /health`、`POST /v1/chat/completions`（仅 `stream=false`；`tools` 透传，工具调用以 OpenAI `tool_calls` 格式返回）。
- 可选 `--api-key` 要求 `Authorization: Bearer <key>`；默认只监听 `127.0.0.1`。
- 全部推理在本机完成：不联网、不消耗任何 AI 平台 token、可无限次调用；费用只有自己的电和硬件。
- 局限：当前 1.5B 权重仍处于「协议可跑、任务能力很弱」阶段（种子评测 0/4），适合本地协议演示或换更强底座后的接入层；不要期待它替代云端大模型。

## 采集轨迹 → 导出 SFT 数据

```bash
# 逐个跑 seed 任务（自动模式，无交互），每次运行的轨迹写到 traces/
python - <<'PY'
import json, pathlib
from sojourner.agent import Agent
from sojourner.llm import OpenAICompatLLM
from sojourner.permissions import Policy

llm = OpenAICompatLLM()
root = pathlib.Path("traces").resolve()
for line in pathlib.Path("data/seed_tasks.jsonl").read_text(encoding="utf-8").splitlines():
    item = json.loads(line)
    ws = pathlib.Path("runs") / item["id"]
    result = Agent(llm, ws, policy=Policy(ws, "auto"), trace_dir=root).run(item["task"])
    print(item["id"], result.success, result.steps)
PY

# 只导出成功运行；产出每行一条 {"messages": [...]}
sojourner export traces -o data/sft.jsonl
```

想提高数据质量，建议人工或规则过滤掉失败、绕路、靠运气通过的轨迹，并保留更多样化的任务。

## 自博弈验证数据（自动判分筛选）

```bash
python train/self_play.py --local-model checkpoints/sojourner-lora-merged \
    --attempts 2 --samples 2 --out data/auto_sft.jsonl
```

- `data/selfplay_tasks.jsonl` 里有 6 个带自动校验的小题（文件存在 + 命令退出码/关键字），每个任务做 2 次 rollout（best-of-2 采样）。
- 只有「循环以 finish 结束」且全部 checks 通过的轨迹才会写入 `data/auto_sft.jsonl`，建议人工复核后再并入 SFT 数据集。
- 本机 v5 实测：**0/12 通过**（模型出现 `python3` 不写文件就运行、`write_file` 参数 JSON 损坏、失败后仍 `finish` 谎报成功等），因此未生成自动数据、也未用未验证数据重训。
- Windows 下 `run_shell` 会把 `python3` 规范为 `python`（`sojourner/tools.py::_normalize_command`），避免命令因别名不存在而失败。

## 训练 Sojourner（LoRA / QLoRA）

底座必须选择许可证允许微调与蒸馏的开源权重，例如 `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B`（MIT）。
DeepSeek 官方明确允许蒸馏与商用；分发衍生模型时保留许可与版权声明、注明修改，并遵守其使用限制。

```bash
# 推荐配置：assistant-only 损失 + 15% 验证集 + 早停 + 合并权重（本仓库 v5 权重即由此命令产出）
# 1.5B 全量 fp16 LoRA 可在 6GB 显存跑（实测见下）；7B+ 建议用 --qlora 且 16GB 以上显存
python train/train_lora.py \
    --base deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B \
    --data data/sft.jsonl \
    --output checkpoints/sojourner-lora \
    --epochs 4 --lr 1.5e-4 --lora-r 16 --lora-alpha 32 \
    --max-len 1024 --batch-size 1 --grad-accum 2 \
    --val-ratio 0.15 --assistant-only --early-stop-patience 2 --merge
```

产物：`checkpoints/sojourner-lora`（末轮适配器 + `best/` 最优适配器，合计约 163MB）与
`checkpoints/sojourner-lora-merged`（由 best 适配器合并出的 fp16 权重，约 3.4GB，即 Sojourner 模型）。
也可以先单独训练、再自行用 PEFT 合并（见 `MODEL_CARD.md`）。

- `--assistant-only`：只在 assistant 输出（文本 + 工具调用）上计算损失，提示词与工具结果 token 的 label 置 `-100`。
  依赖 `native_format.render_segments` 的分段渲染，仅支持 DeepSeek 原生格式的 tokenizer；可训练 token 占比 14%–48%（中位 42%）。
- `--val-ratio 0.15`：按 `--seed` 确定性切出验证集，每轮结束打印 `eval_loss`。
- 最优 checkpoint 选择：启用验证集时，`TrainerCallback` 会在每轮评估后把 `eval_loss` 最低的适配器保存到
  `<output>/best`（根目录始终保留末轮适配器）；`--merge` 优先合并 `best` 适配器；训练摘要写入
  `<output>/training_summary.json`（步数、train_loss、best_eval_loss、best_epoch、耗时等）。
- `--early-stop-patience N`：连续 N 轮 `eval_loss` 未改善时提前停止（默认 0 = 关闭）。

> 训练要点：DeepSeek-R1 自带的 chat template 只在助手消息 `content=None` 时才渲染 `tool_calls`，
> 且多轮工具输出会被插到同一轮的多条调用之间。因此 `train_lora.py` 改用
> `native_format.render_transcript` 显式渲染 `<｜tool▁calls▁begin｜>…<｜tool▁calls▁end｜>` 与
> `<｜tool▁outputs▁begin｜>…<｜tool▁outputs▁end｜>`，本地推理 `local_hf.py` 用同一套格式解析。

用 vLLM / llama.cpp 起 OpenAI 兼容服务时，需要配套与 `native_format.py` 一致的对话模板与工具解析器；
在当前仓库里，只有 `--local-model` 本地后端经过端到端验证。

## 本机实测结果（GTX 1060 6GB）

验证环境：Windows + Driver 582.78；PyTorch `2.7.1+cu126`；transformers `4.53.2`、peft `0.16.0`、
datasets `3.6.0`、accelerate `1.9.0`；底座 `DeepSeek-R1-Distill-Qwen-1.5B`（MIT，bf16 权重 3.55GB）。

实测命令（即上面「训练 Sojourner」的推荐命令）：

```bash
PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:64 python -u train/train_lora.py \
  --base models/DeepSeek-R1-Distill-Qwen-1.5B --data data/sft.jsonl \
  --output checkpoints/sojourner-lora --epochs 4 --lr 1.5e-4 \
  --lora-r 16 --lora-alpha 32 --max-len 1024 --batch-size 1 --grad-accum 2 \
  --val-ratio 0.15 --assistant-only --early-stop-patience 2 --merge
```

- 数据：48 条样本按 seed 42 切成 41 训练 / 7 验证（渲染长度 235–1022 token）；可训练参数 18,464,768 / 1,795,552,768（1.03%）
- **84 步、1010.2 秒（约 16.8 分钟）**；train_loss 0.5041
- eval_loss 逐轮：1.195 → **1.074（第 2 轮最佳）** → 1.077 → 1.080；第 4 轮触发 `--early-stop-patience 2` 早停
  （验证集在 v5 换成了 7 条新样本，数值与 v4 不可直接比较）
- `--merge` 合并的是第 2 轮最优适配器（`checkpoints/sojourner-lora/best`），根目录保留末轮适配器；摘要见 `training_summary.json`
- `per_device_eval_batch_size=1`：默认 eval batch 8 × 1022 token 在 6GB 卡上会 OOM，已固定为 1
- 显存峰值约 6.0GB（贴近 6GB 上限，WDDM 有少量溢出）
- 本地 Agent 端到端（`--local-model`，`mode=auto`，单次约 30 秒）：
  - `Create hello.py that prints 'hello from Sojourner' and run it.` → 3 步成功：`write_file → run_shell`（返回 `hello from Sojourner`）`→ finish`
- 种子任务评测（`python train/eval_agent.py --local-model checkpoints/sojourner-lora-merged --limit 4 --max-steps 8`，默认 `max_new_tokens=512`）：
  **产物校验通过 0/4，循环完成 4/4**。评测要求「循环以 finish 结束」且「文件存在 + 命令退出码/关键字」全部通过才算通过：
  - `mathops` 0/3：第 1 步生成退化，解析为空回复，两个文件均未写出
  - `word_count` 1/3：只写出空的 `sample.txt`，没有 `count_words.py`
  - `todo_cli` 0/3：共 7 步，写了 `todo.json` 但未写出 `todo.py`
  - `csv_summary` 2/3：`data.csv` 与 `csv_summary.py` 都已写出，但脚本 `print(next(iter(rows))` 缺右括号，`SyntaxError` 导致命令检查失败
  与 v4（`mathops` 2/3、`csv_summary` 1/3）相比，v5 的进展分散在不同任务上，整体仍为 0/4；1.5B 模型写出长脚本仍不可靠。
- best-of-N 采样实验（`--samples 3 --temperature 0.7 --limit 3 --max-steps 8`）：
  **passed 0/3，completed 3/3**。`mathops` 不再第 1 步空回复，而是走满 7 步并写出 `test_mathops.py`（缺 `mathops.py`，导入失败）；
  `word_count` 1/3、`todo_cli` 0/3。采样选择能救回重复退化的起始，但没有把任何任务推过产物校验。

## 已知局限

- 48 条样本只能让模型记住工具调用协议与一批模板化任务，**泛化很弱，不是通用编程模型**；
  要得到真正可用的 Sojourner，需要按上文采集几百条真实轨迹、扩大 held-out 验证集并配合 `--assistant-only` 训练。
- 验证集只有 7 条，eval_loss 在第 2 轮后回升；已按 `eval_loss` 自动保留并合并最优适配器并用早停，但验证集小、最优轮次选择不稳定。
- 模型在较长任务上仍会生成重复退化内容、空回复或代码语法错误（少括号、测试类未继承 `TestCase` 等），导致评测失败；
  评测 0/4、自博弈 0/12 说明 1.5B 底座 + 48 条 SFT 数据还不足以支撑独立开发任务。
- 与云端大模型相比，本项目定位是「本地、零 token、开源可复现的样板与数据/训练/服务全链路」，不承诺在通用能力上超越商业大模型。
- `--assistant-only` 仅支持 DeepSeek 原生格式的 tokenizer；训练脚本要求在 transformers < 5 上运行。
- 本地推理为 fp16、单卡加载，6GB 显存下 `1.5B` 可用；默认贪心解码，`--samples N --temperature T` 可做 best-of-N 采样选择（首个可解析出工具调用的候选胜出）。
  更大的底座请用 `--qlora` 并准备更大显存。

## 发布模型到 Hugging Face（可选）

```bash
pip install -U huggingface_hub
huggingface-cli login
huggingface-cli upload <your-org>/sojourner-1.5b checkpoints/sojourner-lora-merged . --repo-type model
huggingface-cli upload <your-org>/sojourner-1.5b checkpoints/sojourner-lora ./adapter --repo-type model
```

请同时上传本仓库的 `LICENSE`、`MODEL_CARD.md`，并在模型卡中保留 DeepSeek 的版权与许可声明、注明修改。

## 参与贡献

欢迎 issue 与 PR，尤其是：更多真实轨迹数据、assistant 段 label 掩码、新工具与权限规则、英文文档。
请先阅读 [CONTRIBUTING.md](CONTRIBUTING.md)。底线：只接受 clean-room 代码与自有/明确授权的数据。

## 许可证与致谢

- 本仓库代码、SFT 数据与适配器权重：MIT，见 [LICENSE](LICENSE)。
- 底座模型：[DeepSeek-R1-Distill-Qwen-1.5B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B)
  （DeepSeek-R1 以 MIT 许可发布；其底层 Qwen2.5 架构为 Apache-2.0）。再分发衍生模型时请保留相应声明。
- 训练依赖 [🤗 Transformers](https://github.com/huggingface/transformers)、[PEFT](https://github.com/huggingface/peft)、
  [Datasets](https://github.com/huggingface/datasets)、[Accelerate](https://github.com/huggingface/accelerate)。
- 本项目与 Anthropic、DeepSeek 均无关联，也未获其背书。
