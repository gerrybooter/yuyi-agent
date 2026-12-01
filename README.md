# Yuyi Agent (余忆)

> **English Overview** — A local, reproducible research prototype for **long-term multi-session conversational LLM agents** focused on **memory lifecycle management and conversational restraint** (v0.2.0, ongoing B.Sc. thesis project).
>
> - **Motivation:** Rather than relying on static profile rewriting (which causes factual drift) or flat always-on similarity retrieval (which surfaces trivial or outdated details awkwardly), Yuyi separates immutable raw messages from structured memory items and governs *what persists, how memories fade or consolidate across sessions, and when memories should be expressed implicitly vs. explicitly*.
> - **Key Implemented Mechanisms:**
>   - **Provenance-Grounded Storage (SQLite3):** Immutable raw messages separated from structured memories (`episode`, `fact`, `habit`, `impression`, `agent_stance`) with schema validation and verbatim user-quote verification.
>   - **Selective Memory Lifecycle:** Importance-differentiated exponential decay, smooth reproducible probabilistic fading for single episodes, strict cross-session independent-event reinforcement (system retrieval never self-reinforces), tentative-to-confirmed habit evolution, and multi-source impression consolidation.
>   - **Conversational Restraint & Controllability:** Three-tier temporal timeline (24h cross-session verbatim + 1–14d daily footprints + long-term memory), dual-channel prompting (implicit communication cues vs. explicit facts/episodes), session-level recall cooldowns, user deletion/rejection blocklists, and safe per-session deletion.
>   - **Dual-Mode Evaluation UI:** Clean user-facing chat mode (suitable for blind evaluation) + developer workbench with isolated strategy spaces (`lifecycle`, `summary`, `none`), simulated clock progression, and per-turn prompt/injection diagnostics.
> - **Stack & Verification:** Python 3.11+, FastAPI, Pydantic, SQLite3, vanilla HTML/CSS/JS, OpenAI-compatible Chat & optional Embedding APIs, plus a zero-cost offline rule demo mode. **70 automated unit/regression tests (`pytest`)** and offline mechanism/replay checks pass; formal live-LLM comparative ablations and human evaluations are currently in progress.
> - **Quick Start:** `python -m venv .venv && .\.venv\Scripts\python.exe -m pip install -r requirements.txt && .\.venv\Scripts\python.exe run.py` (or double-click `启动余忆.cmd` on Windows).

---

# 余忆 Yuyi Agent（中文说明）

一个支持跨会话情景记忆与相处默契演化的本地聊天原型。当前版本 **0.2.0**，底座人格固定，通过外部记忆管理具体经历、试探性/稳定相处习惯及跨多次独立经历巩固的日常牵挂，观察它们怎样影响后续回应。

## 启动

Windows 双击项目根目录的 **`启动余忆.cmd`**。首次运行会在项目 `.venv` 中安装依赖，随后打开浏览器。默认使用 8765 端口；占用时自动尝试至 8785，实际地址会显示在控制台。关闭控制台或按 Ctrl+C 停止服务。

启动器通过 `/api/health` 确认服务可用后，才显示“余忆已就绪”并打开浏览器。启动超过30秒会提示查看 `data/logs/startup.log`。如果旧启动窗口已因选择文字进入暂停状态，可先按 Esc，再按 Ctrl+C 关闭后重新启动。

也可以在项目根目录打开 PowerShell 并运行：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py
```

运行环境：Python 3.13 已验证；依赖与完整锁定列表分别在 `requirements.txt` 和 `requirements-lock.txt`。服务仅监听 `127.0.0.1`，定位是单机原型，没有账号认证，不应作为多人服务公开。

## 开始体验

1. 点击右上角“体验一段示例”，创建独立的合成演示空间。之前的示例会话已经包含考试经历和“倾诉时先倾听”的明确要求。
2. 新会话输入“最近面试的事又让我心烦。”，查看回应，再到“研究台”查看实际提供的记忆。
3. 点击“留下的记忆”，检查原文来源、修订内容、归档或撤回。新开聊天保留当前空间的记忆，不共享上一会话的近期窗口。

**初始是规则演示。** 少量固定规则负责抽取、巩固和回复，它只能演示流程，不是实际 LLM，不证明自然度、泛化能力或真人感。

自由聊天需要在左下角“模型设置”中选择真实模型，填写自己的 **OpenAI 兼容 Chat Completions 地址、模型名称和密钥**。地址示例为 `https://你的服务/v1`，程序在其后请求 `/chat/completions`。本地免密服务可不填密钥。先保存并测试连接，再开始聊天。模型不支持 JSON 模式时可取消对应选项；返回内容仍须通过本地结构校验。

也可复制 `.env.example` 为 `.env` 配置。网页保存的设置优先于环境默认值。密钥默认仅在进程内保留；勾选“将密钥保存在本机”后，会明文保存在被 Git 忽略的 `data/settings.json`。读取设置不会回传密钥。发送真实聊天后，当前输入、必要近期对话和选定记忆将交给所配置的模型服务处理。

模型失败会明确报错，保存用户消息，支持以同一请求标识重试；不会悄悄换成规则回复。抽取或巩固失败时可以继续生成回复，但本轮不会伪造新记忆，研究台会显示提示。

若提示网络权限限制/WinError 10013，服务可能由受限终端启动，尚未完成密钥鉴权。关闭旧服务后，在正常桌面环境双击启动脚本；不要据此反复更换密钥。HTTP 401表示鉴权失败，402表示API余额不足，连接超时、等待回复超时和参数错误会分别提示。

## 三种独立记忆空间

| 方式 | 跨会话提供的内容 |
| --- | --- |
| 情景与生命周期 | 按相关性、保留价值和当前保持值选择活跃记忆；支持按时间归档、试探性习惯演化、跨事件巩固印象，以及显式追问时的归档回溯 |
| 整理摘要 | 使用相同候选，调用模型整理、去重并压缩摘要；不因时间自动归档 |
| 关闭跨会话记忆 | 仅使用当前会话最近最多12条历史消息和当前输入 |

空间创建时选择方式，之后固定。不同空间拥有不同用户与伙伴标识，消息、记忆及查询相互隔离。这是开发对照入口，**不是原开题 A/B/C 方法的完整复现**。

当前默认采用中文主题及二元字串相似度（无需额外密钥即可运行）；同时在“模型设置”中支持**选配兼容 `/embeddings` 的向量检索接口**（向量保存在本地 SQLite，无需安装专门向量数据库）。同一情绪不足以让两条经历相关；回复上下文拆分为【隐式相处分寸与牵挂】与【显式过往经历与事实】双栏，各组统一最多 6000 个 UTF-8 字节。

## 记忆操作的含义

- **归档与显式回溯**：强度低于阈值的记忆自动归档、退出日常检索，保留卡片、来源和聊天记录；当用户明确追问旧事（如“你还记得之前说过的……吗”）时可按相关性穿透回溯归档卡片。
- **试探性相处习惯**：未限定为“今天/这次”的沟通方式吐槽会先建立低初始强度（`0.38`）、短半衰期（`5` 天）的试探性习惯——单次抱怨约一周自动归档淡出；跨不同会话或日期再次印证则自动升级为长期默契。
- **累积印象巩固**：同一具体主题跨会话/跨日累积 ≥3 次独立经历时，自动调用巩固模块生成带全部原文来源关联的“沉淀的印象与牵挂”，替代定期模糊改写文本的做法。
- **撤回**：不再作为可用外部记忆，保留历史记录。
- **修订内容**：保存操作记录。为避免旧信息从近期对话再次进入，修订、撤回和明确更正会重建生成使用的近期窗口；聊天原文仍可浏览。
- **删除卡片**：删除卡片、其来源关联及该卡片的变更记录。原始聊天、历史回复和历史调试快照仍保留；这不是“擦除所有用户数据”。
- **独立经历确认**：对话跨不同会话或满足时间间隔（≥12小时）且非旧事复述时可自动确认独立新事件；研究者仍可在卡片详情中手动指定事件标识。
- **模拟时间**：研究台仅推进当前空间的时钟，用于检查淡化；不会修改系统时间。当前没有后退功能，试验应使用独立空间。

## 检查与重放

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe scripts\run_checks.py
.\.venv\Scripts\python.exe scripts\compare_strategies.py
# 复跑原归档截断作为对照
.\.venv\Scripts\python.exe scripts\compare_strategies.py --episode-fade binary
# 若已在页面配置真实模型（如 DeepSeek），可加 --live 生成真实回复盲读对比表：
.\.venv\Scripts\python.exe scripts\compare_strategies.py --live
```

`run_checks.py` 读取 `experiments/trajectories.json`，使用原归档截断重放人工开发轨迹并生成 `artifacts/mechanism-checks.json`。`compare_strategies.py` 读取 `experiments/companion_trajectories.json`，对比整理摘要（`.md` 快照风格）、无淡化检索与生命周期，输出 `artifacts/strategy-comparison.md`。生命周期探针默认启用单次经历的概率淡出，使用 `--episode-fade binary` 切回原归档截断并生成 `artifacts/strategy-comparison-binary.md`。`--seed` 控制探针准入抽样和盲读顺序。默认采用离线规则演示，测试题和期望答案不参与构建。

截至2026-12-01，累计 **70 项自动测试（`pytest`）**、离线检索探针及多会话策略对比检查全部通过。DeepSeek官方接口已完成真实连接检查；正式大规模独立测试集和用户体验评价仍待开展。

可选的布局回归检查使用临时Chrome和100条合成消息，不读取个人浏览器资料、不调用模型：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-ui.txt
.\.venv\Scripts\python.exe scripts\check_layout.py
```

## 代码从哪里看

| 文件 | 输入、处理与输出 |
| --- | --- |
| `yuyi/provider.py` | 当前原文及已知记忆 → 模型候选抽取、可选 Embedding、累积巩固、摘要或双栏回复；规则演示另有明确入口 |
| `yuyi/memory.py` | 有引文候选 → 来源校验、试探性习惯演化、淡化、混合检索、独立证据强化、印象巩固与归档回溯 → 记忆和操作日志 |
| `yuyi/service.py` | 当前消息 → 构建双栏上下文、调用模型、持久化 → 回复与本轮调试记录 |
| `yuyi/store.py` | SQLite 表、平滑迁移、按空间查询、事务和来源关联 |
| `yuyi/app.py` | 本地 HTTP 接口与界面资源 |
| `yuyi/static/` | 聊天、记忆管理和研究台，无前端构建步骤或外部 CDN |

下一步建议运行 `scripts/compare_strategies.py --live` 用真实模型盲读对比整理摘要与生命周期的回复分寸，再冻结开发集参数并扩充正式测试集。候选规则仍待验证。
