# agent-rag

基于 DeepSeek Function Calling 的文档问答 Agent：本地向量检索（bge-small-zh）+ ReAct 工具循环 + 会话记忆，配套**两层评测**（检索层 L1 / 端到端 L2）和 **before/after 对照实验**。

## 指标总表

| 指标       | 数值                                                                                                    | 出处                                                             |
| -------- | ----------------------------------------------------------------------------------------------------- | -------------------------------------------------------------- |
| 语料规模     | 672 篇 md，**9464 块**（已去重 536 个逐字重复块），309 万字符，中文自然语言占比 75.8%                                        | `data/index_v6.npz` vectors (9464, 512)；`docs/corpus.md` / `docs/source-type.md` |
| 检索延迟     | 10000 块纯向量 p50 **9.32ms** / p99 13.59ms，内存 19.5MB；**块数 57×（175→10000），延迟只涨 1.7×**（耗时大头是 query 编码） | `eval/measure_latency.py`；`docs/eval.md` §7.10                  |
| 混合检索（P2） | 向量 + BM25（中文 2-gram）+ **RRF k=60**：72 题 R@1 **48.61% → 55.56%**、R@5 79.17→88.89%、R@20 87.50→91.67%；12 组参数下 R@1 恒定（零调参） | `docs/eval.md` §11 · `eval/ablate_bm25.py`                       |
| 向量库（P3）  | Chroma，**迁移前后 top-10 重叠 99.6%、R@1 差仅 1 道并列分题**；增量 1 篇（10 块）**25ms** vs 全量 8.6s ≈ **340×**。**换库理由是 filter/增量/持久化，不是性能** | `docs/eval.md` §12 · `eval/verify_vstore.py`                     |
| 来源治理（P1/P4） | `source_type` 五级打标（official 4.9% / textbook 36% / tutorial 34% / note 25% / self 0.1%）。**硬过滤不可用**：官方题 R@1 +5.5pp，但 gold 在教程/笔记的 20 题直接归零；query 路由精确但零收益（命中产品名的题本来就对）。**改用软先验 α=0.08**：官方题 R@1 55.6→**58.3%**、R@5 88.9→91.7%，分层题无损 | `docs/source-type.md` · `docs/eval.md` §12/§16/§17 · `eval/exp_prior.py` |
| rerank 阈值 | 重扫后最优从 0.70 **上移到 0.75**：R@1 70.83%、1761ms（全量精排 69.44%、2222ms）；跳过率仅 20.8%（1 万块下 top-1 分数整体变低）；稳态单次精排 488–693ms（CPU），冷启动含模型加载约 6s | `docs/eval.md` §13.1 · `eval/scan_threshold.py`                   |
| 混合检索全栈 | RRF(k=60) + 软先验(0.08) + 条件精排(T=0.75，跳过 21%)：官方题 R@1 **72.22%**、R@5 91.67%；**分层题（gold 在教程/笔记）R@1 30→50%、R@5 55→75%**（精排对碎文档同样有效） | `docs/eval.md` §11–17 · `eval/exp_prior.py` |
| L2 端到端（主链路 vs 基线） | 10 题 × 3 轮：答案命中 **63.3% → 100%**；**答对且有依据 50% → 93.3%**；虚构引用 0；步数 4.23→3.37；上下文 −32%；耗时 +69%（精排） | `docs/eval.md` §18 · `eval/l2_base3.json` / `l2_main.json` |
| 条件扩展（P5） | `AGENT_EXPAND=auto`：仅在分差 <0.03 / 文档 ≤3 块 / 命中块 <150 字符时扩；proxy 77.8%（none 76.4%），上下文 1739 vs neighbor 1905 | `docs/eval.md` §13.2 · `eval/proxy_expand.py`                     |
| L2 端到端   | 每题独立 session（含 `run_tag`，防跨轮污染）；10 题 × 2 轮：none 13/20、neighbor(w2/cap3000) 9/20（**扩展稀释注意力**）、auto 11/20；虚构引用 0 | `docs/eval.md` §10.6–10.7 · `eval/l2_*.rows.json`                 |
| 会话记忆     | 保留最近 3 轮原文 + 一条 ≤200 字摘要（temperature=0），SQLite 持久化（`data/app.db`）                              | `app/memory.py` / `app/store.py`                                  |
| Agent 循环 | ReAct 上限 5 步，超限强制收尾；(工具名, 参数) 去重拦截绕圈；工具返回 >2000 字符截断                             | `app/agent.py` / `app/tools/registry.py`                          |
| 题集规模 | 人工 10 题（含 keys，可判分）+ 合成 72 题（仅 chunk 级 gold，**L2 不可判分**，只用于 L1）                      | `eval/questions.jsonl` · `eval/questions_synth4.jsonl`             |

## 架构

两条链路（完整 mermaid 图、数据形态表、失败路径表见 `docs/architecture.md`）：

- **离线**：`data/raw` + `data/append` → `ingest.py`（切分 + 编码 + 落盘 `index_v2.npz` / `chunks_v2.jsonl`）
- **在线**：`POST /ask` → `memory`（取历史/摘要）→ `agent`（ReAct 循环，调 `search_docs` / `calc` / `lookup`）→ deepseek-chat → 答案 + 来源脚注

| 组件        | 选择                                                   | 理由                                            |
| --------- | ---------------------------------------------------- | ------------------------------------------------ |
| embedding | `BAAI/bge-small-zh-v1.5`，本地 CPU，512 维，L2 归一化         | DeepSeek 无 embedding 接口；本地免费离线；单例加载防双实例          |
| 向量检索      | numpy 全量余弦（`vectors @ query`）                        | 175 块余弦实测 0.05ms，无需引入向量库                      |
| 切分        | 段落聚合 ≤450 字符 + `##` 标题断块 + <80 字短块合并，**零 overlap** | 由文档结构确定边界
| 生成        | `deepseek-chat` + Function Calling                   | Agent 一轮多次调用
| 服务        | FastAPI，路由 `def`内部阻塞调用，用线程池              | `/ask`、`/health`、`/ingest`、`/sessions/{id}` 调试接口 |

![Swagger API](docs/screenshots/swagger.png)
*FastAPI 自动生成的 Swagger 接口文档*

![问答示例](docs/screenshots/ask-demo.png)
*一次问答：answer + sources + steps_count + terminated_by*

![会话记忆](docs/screenshots/sessions-memory.png)
*多轮对话后，早期内容被压缩成 summary*

## 检索层

- 索引与 chunks **成对版本化**：`chunks_path_for()` 从 `index_v2.npz` 推导 `chunks_v2.jsonl`，行数不一致直接 `raise ValueError`。
- `search_docs` 返回带来源与相似度的编号列表，模型直接据此标注引用；`AGENT_INDEX` 环境变量切换被测索引。

## Agent 层（ReAct）

- 三个工具：`search_docs`（语义检索，带来源）、`calc`（字符白名单校验，拒绝裸 eval 注入）、`lookup`（按文件名取全文）。
- 兜底：检索 0 结果直接说明；工具异常作为消息回传模型可重试；达到步数上限强制收尾并声明"基于已有信息"；重复 (工具, 参数) 二次直接拦截。
- 每步落轨迹（`steps`），返回 `terminated_by: final / max_steps / error` 三态。
- system prompt 与工具 schema 内容固定，摘要作为**独立的 system 消息放在主 prompt 之后**

## 评测

**两层，因为成本和可信度完全不同。**

- **L1 检索层**：不调用 LLM，秒级可复现；输出 `Recall@1 / Recall@5 / MRR`，是 before/after 与消融实验的主指标。
- **L2 端到端**：调用 LLM，每题独立 session（答案不进上下文，测的是检索而不是记忆），`repeat=2`。

**题集（分开报，绝不合并）**

| 题集 | 题数 | 来源 | 用途 |
|---|---|---|---|
| 人工题 | 10（v1 组 6 / v2 组 4） | 手写，答案逐条核对自原文 | 真实措辞，代表用户视角 |
| 合成题 | **72**（生成 80，8 题因指代不明剔除并保留 `excluded` 字段） | 从每个 chunk 反向生成（`temperature=0.7`），gold 即该 chunk | 大样本算 Recall@K / MRR |

**L1 结果（`index_v2`，175 块）**

| 题集 | R@1 | R@5 | MRR |
|---|---|---|---|
| 人工题合计 | 60.00% | 90.00% | 0.7500 |
| 合成题（72 题） | 56.94% | 87.50% | 0.7005 |

**rerank 消融（唯一变量：`bge-reranker-base` 开关，`recall_n=20 → top-5`）**

| 指标 | off → on | 变化 |
|---|---|---|
| R@1（合成 72） | 56.94% → **70.83%** | +13.89pp |
| R@5 | 87.50% → **91.67%** | +4.17pp |
| MRR | 0.7005 → **0.8021** | +0.1016 |
| 单次检索延迟（中位） | 9.2ms → **1192ms** | **约 130×** |

- **R@5 为何会上升**：91.67% 恰等于向量的 `Recall@10`，说明 rerank 把原本排在 6–10 名的正确答案捞回了前 5。
- **上界推导**：`Recall@20 = 94.44%` 才是 R@1 的真实上界（**不是 R@5**——该结论只在 `recall_n == k` 时成立）。41→51 题，即只覆盖了 27 题可用空间中的 **37%**。
- **代价如实报**：一次问答常触发 1–2 次检索，等于总耗时 +1.2~2.4s，叠加在 LLM 自身约 2s 之上。
- **条件精排（已实现）**：向量 top-1 分数 ≥ **0.70** 时跳过精排（阈值由 0.45–0.90 扫描选出，0.70 是 R@1 平台的左端点）。跳过率 **34.7%**，估算均延迟 **1590ms → 1041ms（-34%）**；R@1 与全量精排差 1 题，属噪声范围，**不得表述为"精度提升"**。

**判定口径的三次修正**：整串精确匹配 → 归一化 + `keys_all` 实体全含 → 数字实体全含；"虚构引用"从"没命中 key 且带引用"改为"**引用的 .md 文件名不在本轮检索 `sources` 里**"。前两版会把一个 90% 正确的系统报成 83%，并凭空造出 4 个"幻觉"。

**失败归因**：v2 组三题三种性质——Q7 语料命名冲突（历史公告 vs 当前定价页）、Q9 同主题竞争（rerank 靶子）、Q8 跨语言（中文 query → 英文文档，L1 miss 但 agent 改写查询后命中）。合成题里另有 12.5% 完全未进 top-5，主因是细粒度主题混淆（asr/tts、prefix-completion/json-mode）。

**已知局限**：单 gold 标注使 R@1 存在系统性低估；合成题措辞接近原文，指标偏乐观，**不可与人工题合并成"准确率 9x%"**。


## 已知限制

1. **rerank 的延迟代价未优化**：单次检索 9.2ms → 1192ms（约 130×）。三条未实施的改进：条件 rerank（向量 top-1 分数高于阈值即跳过）、`recall_n` 降到 10、BM25 混合检索（针对细粒度主题混淆）。
2. 跨语言召回：中文 query 对英文文档 L1 失败，agent 改写可补偿但不可靠。
3. 无语料时效治理：历史公告与当前定价页命名冲突，靠评测暴露、未自动消解。
4. 会话历史持久化到 SQLite（重启不丢），但**只支持单机、无多用户隔离与鉴权**；`/ask/stream` 只有设计注释未实现；PDF 未接，只收 md/txt。
5. 评测规模有限：人工 10 + 合成 72，L2 有随机性，只作趋势参考。
6. 检索缓存命中率≈0（key 来自模型改写后的 query，同一用户问题每次措辞不同），保留实现但不宣称收益。

## 下一步
条件 rerank（用阈值换延迟） / BM25 混合检索 / 多语言 embedding / 来源优先级

## 快速开始

```bash
# 环境（Windows；系统 Git Bash 的 python 无 pip，必须走 venv，详见 docs/decisions.md）
py -3.12 -m venv .venv
source .venv/Scripts/activate          # 或始终用 .venv/Scripts/python.exe
pip install -r requirements.txt

# .env 需要两行：
#   DEEPSEEK_API_KEY=sk-...
#   HF_ENDPOINT=https://hf-mirror.com   （加速 bge 模型下载）

# 建索引（索引与 chunks 自动成对命名）
python -m app.ingest --index data/index_v1.npz            # before：只入库 data/raw
python -m app.ingest --index data/index_v2.npz --with-append   # after：raw + append

# 起服务（Swagger UI: http://127.0.0.1:8000/docs）
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000

# 评测
python -m eval.run_eval --layer l1 --index data/index_v1.npz --out eval/result_v1.json
python -m eval.run_eval --layer l1 --index data/index_v2.npz --out eval/result_v2.json
AGENT_INDEX=data/index_v2.npz python -m eval.run_eval --layer l2 --repeat 2 --out eval/result_l2.json

# 检索延迟实测
python eval/measure_latency.py
```

## 目录结构

```
app/         # embedding.py / ingest.py / retrieve.py / agent.py / memory.py / llm.py / main.py / tools/
data/raw     # 原始语料（2 篇）
data/append  # 扩充语料（29 篇，已按切分约束清洗）
data/append-excluded/  # 语料原始抓取件归档（46 篇，可对照）
docs/        # architecture / decisions / corpus / eval
eval/        # questions.jsonl / run_eval.py / result_*.json 
```

## 文档

- `docs/resume.md` — 简历条目、每个数字的出处、8 条追问答案、不能说的话

- `docs/architecture.md` — 架构图、数据形态、状态存放位置、失败路径表
- `docs/decisions.md` — 设计决策记录
- `docs/corpus.md` — 语料来源、清洗动作与理由
- `docs/eval.md` — 评测终版：结果总表、L1/L2 明细、判定口径的三次修正、结论与 W4 输入
