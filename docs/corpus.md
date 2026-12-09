# 语料来源与清洗记录

> 更新：2026-11-21。原始抓取件（46 个文件）全部保留在 `data/append-excluded/`，本目录 `data/append/`（29 篇）是清洗后的入库版本。清洗/审计脚本在 `eval/`（clean_corpus.py / corpus_audit.py / final_metrics.py），可复跑。

## 来源

- **DeepSeek API 官方文档 27 篇**（api-docs.deepseek.com 中文站，路径加 `.md` 直出 markdown）：
  - API 参考：create-chat-completion、create-completion、get-user-balance
  - 指南：thinking-mode、tool-calls、kv-cache、vision、anthropic-api、json-mode、chat-prefix-completion、fim-completion、web-tools、responses-api、search、files-api、build-a-chatbot、document-parsing、safety、asr、tts、conversation-title
  - 快速开始/公告：pricing、error-codes、rate-limit、token-usage、updates、news251201、news261113
- **开源项目 README 2 篇**（GitHub raw）：fastapi、sentence-transformers

## 为什么只留 2 篇英文 README

初版抓了 16 篇 README + 14 篇 DeepSeek 文档共 30 篇，审计（corpus_audit.py）发现：总 30.4 万字符 ≈ **905 块**（目标 100–200），英文字母占比 **92.6%**（bge-small-zh 对英文召回明显偏低，且 16 篇英文会让"召回差"分不清是语料问题还是模型问题）。因此只保留与本项目直接相关的 fastapi、sentence-transformers 两篇并截取核心节，其余 14 篇 README（chroma、faiss、gradio、httpx、langchain、llama_index、openai-python、pandas、pydantic、pymilvus、redis-py、starlette、uvicorn、tiktoken）移入 `append-excluded/` 未入库。缺口用 16 篇新增 DeepSeek 官方中文页补齐。

## 清洗动作（只删不改写，内容零杜撰）

1. **删 >20 行代码块**：初版 13 篇共 640 行长代码，会触发段内硬切、产生无意义块。≤20 行的短代码保留（真实技术文档都有代码）。
2. **超长表格（>450 字符）转"列名：值"要点列表**：整表进同一块会稀释语义向量，转列表后每条一个段落边界。pricing 的模型细节宽表是文档导出伪影（同一列重复 3 次），重建为 3 列（属性 | deepseek-flash | deepseek-v4-pro），单元格内容逐字照抄。
3. **段落 >450 字符按句切分**：无句号边界的整句按 `；，、` 兜底切，杜绝句中硬切。
4. **JSON schema 元数据行剔除**（`- type: string` 之类）；create-chat-completion 按 9 个核心参数过滤（messages/model/temperature/max_tokens/stream/thinking/reasoning_effort/response_format/top_p），工具相关参数由 tool-calls 专题文档覆盖。
5. **图片行、纯链接噪声删除**。
6. **整篇移除 2 篇**：multi-round-chat（与 thinking-mode 的"多轮对话拼接"讲同一规则，查重虽未触发但主题重叠）、list-models（218 字 < 300 字下限，模型信息与 pricing 重复）。

## 每篇节选范围

按节白名单机械抽取（如 thinking-mode 只留"开关与强度控制""多轮对话拼接"两节；web-tools 只留概念/引用/计费/错误；create-chat-completion 只留接口/鉴权/请求体参数描述，跳过响应示例与代码示例）。选节标准：**概念与规则文字保留，请求/响应示例代码删除**——用户问的是概念，不是代码。完整原文都在 `append-excluded/` 可对照。

## 最终指标（2026-11-21 复测）

| 指标 | 清洗前 | 清洗后 | 要求 |
| --- | --- | --- | --- |
| 总字符 | 30.4 万 | **5.2 万**（append 5.0 万 + raw 0.1 万） | ≥3 万 ✓ |
| 实测块数 | ~905（估算） | **175**（index_v2 实测 vectors (175, 512)，含 raw 7 块） | 100–200 ✓ |
| 单篇块数 | 最大 131 块 | **1–14 块**，300–1500 字为主 | 2–6 块 ✓ |
| 长代码块（>20 行） | 640 行 | **0** | 0 ✓ |
| 超长段落（>450 字） | 多篇存在 | **0** | 0 ✓ |
| 超长表格（占整块） | 多张 | **0**（>450 字符均已转列表） | ✓ |
| 整篇英文文档 | 16 篇（占 83%） | **2 篇**，英文正文约 1200 字符 ≈ 自然语言部分的 12% | ≤20% ✓ |
| 内容重复（40 字符 shingle） | 无 | 无 | ✓ |
| `##` 分节 | 1 篇缺失 | 27/29 有 `##`；2 篇例外见下 | 基本满足 |

## 已知例外（面试可讲）

- **官方页面间模型命名不一致（2026-11-22 评测实证）**：news251201 是 2025-12-01 的历史公告，用 DeepSeek-V3.2 / DeepSeek-V3.2-Speciale；pricing 是当前定价页，用 deepseek-flash / deepseek-v4-pro。同一语料库里两套命名并存，检索到旧公告的题会答出"旧名字"。约定：**以 pricing 页为准**。评测 Q7 **保留原问法、不加限定词**，作为"多来源冲突"的固定用例暴露问题（加限定词等于把冲突藏起来，测不出系统缺陷）；待"来源时效/优先级元数据"机制上线后，再用同一题验证是否真的解决。教训：语料是随时间演进的官方文档，历史公告天然带旧事实。
- **deepseek-news251201、deepseek-conversation-title 无 `##` 分节**：两篇都是单主题短页，且所有段落已 <450 字符——聚合切分只会落在段落边界，"句中硬切"这个失败模式不会发生，故保留并在评测时留意。
- **deepseek-web-tools 5040 字符（约 14 块）超单篇上限**：联网工具/搜索是 Agent 核心特性，信息量优先；若评测发现它霸占 top-5，再删"用量与计费"节。
- **中文文档里的拉丁字符占比偏高（字母口径 ~54%）**：主要是模型名（deepseek-flash）、参数名（reasoning_effort）、URL 等技术标识与 ≤20 行短代码，不是英文文档；真正的英文正文只有 fastapi/sentence-transformers 两篇。

## 第二轮扩充：175 → 497 块（2026-12-06）

目标：500 块量级且中文为主。索引 `data/index_v3.npz`（chunks 自动配对 `chunks_v3.jsonl`）。

### 来源与做法

- **FastAPI 中文官方文档**（`fastapi/fastapi` 仓库 `docs/zh/docs/`，官方翻译的真 markdown，有 `##` 结构）：tutorial 40 页 + advanced 33 页，全部下载到 `data/append-raw/`（84 文件、43.7 万字符）。
- **DeepSeek 剩余 13 篇**：8 篇 agent 集成（claude_code / codex / openclaw / opencode / qoder 等）、latest_reminder、ocr、api/create-response、api/create-message、api/asr。
- 清洗（`eval/clean_corpus_zh.py`）：剥 frontmatter、`{* ... *}` 代码引用、`{ #anchor }`、`/// tip` 提示标记、图片/`<dfn>`；删 >20 行代码块；>450 字符段落按句切。正文零改写。
- 择优（`eval/select_corpus_zh.py`）：用项目真实 `split_text` 逐篇测块数，按"自然语言中文占比 ≥50% 且 ≥3 块"过滤，再按纯度贪心取到目标块数。选中 **49 篇 / 322 块**，未选 35 篇在 `data/append-v2/excluded/`。

### 淘汰的 35 篇（原因）

纯度最低几篇：`deepseek-api-asr`（20%，正文多为请求/响应示例）、`fastapi-zh-tutorial-request-form-models`（23%，1 块）、`deepseek-api-create-message`（31%，18 块全是 schema 字段表）、`deepseek-ocr`（41%）、`fastapi-zh-advanced-middleware`（41%）、`deepseek-agent-claude-code`（47%，11 块几乎全是配置清单）、`fastapi-zh-tutorial-metadata`（50%，14 块字段表）。其余为纯度达标但超出 500 块配额的。

### 最终指标（2026-12-06 实测）

| 指标 | 第一轮（v2） | 第二轮（v3） |
|---|---|---|
| 文件数 | 31（raw 2 + append 29） | **80**（raw 2 + append 78） |
| 块数（真实 split_text） | 175 | **497** |
| 总字符 | 5.2 万 | **14.0 万** |
| 自然语言中文占比 | 66.4% | **74.2%** |
| 单篇块数 | 1–14，中位 6 | 3–17，**中位 6** |
| >450 字段落 / >20 行代码块 | 0 / 0 | **0 / 0** |
| 高相似文档对（shingle >0.25） | 无 | **无** |

### 已知代价（实测，如实记录）

- **单篇 >10 块 5 篇**（codex 17、custom-response 15、bigger-applications 14、settings 11、path-operation-advanced-configuration 11），超出第一轮"2–6 块"的自我约束；理由是它们本身是连续教程章节，硬截断会破坏语义单元。
- **Q10 的预期 source 变模糊**：Starlette 在 15 篇、Pydantic 在 17 篇中文 FastAPI 页里出现，原本唯一的 `fastapi.md` 不再是唯一正确来源。这是扩语料的真实副作用，已在 docs/eval.md 第七节记录，不再算"命不中"。
- **检索退化**：175 → 497 块后 v1 组 R@1 6/6 → 5/6（Q6 掉到 rank 2，与"余量仅 0.035"的预测一致），synth 72 题 R@1 56.9% → 52.8%。这正是 rerank 的收益空间。
- **实验纯净性已验证**：扩容时原有 29 篇零改动（`git status` 全为 `??`、无 `M`），因此 `chunk_id` 不漂移、72 道合成题的 gold 仍然有效——v2→v3 的对比只变了"语料规模"一个变量。**这一点必须记：若原有文件被改写，chunk_id 整体漂移，跑出来的"R@1 暴跌"是假的。**

## 面试一句话版本

"语料来自 DeepSeek 官方文档 40 篇 + FastAPI 中文官方文档 49 页 + 2 篇相关英文 README，原始抓取件全部保留可对照；按自己的切分器倒推约束——只收 md、必须有标题分节、段落 <450、代码 ≤20 行、超长表格转列表——两轮清洗做到 14 万字符 497 块、中文自然语言占比 74%，删了什么为什么都有记录（本文档）。"

## 第三轮扩充：497 → 2000 块（2026-12-06）

目标：2000 块量级。索引 `data/index_v4.npz`。

### 来源

| 来源 | 仓库 | 候选 | 选中 |
|---|---|---|---|
| RAG 教程（all-in-rag） | `datawhalechina/all-in-rag` | 34 篇（含英文版） | 19 篇 / 321 块 |
| RAG 应用开发（llm-universe） | `datawhalechina/llm-universe` | 11 篇 | 3 篇 / 267 块 |
| 提示工程（prompt_engineering） | 同上 `data_base/knowledge_db` | 9 篇 | 5 篇 / 79 块 |
| LLM 知识笔记 | `wdndev/llm_interview_note` | 96 篇 | 29 篇 / 428 块 |
| 开源模型部署教程 | `datawhalechina/self-llm` | 268 篇 | 26 篇 / 372 块 |
| 动手学深度学习 | `d2l-ai/d2l-zh` | 115 章 | 10 篇 / 235 块 |

原始下载 533 篇（`data/append-raw2/`，中文正文 110 万字），未选入的在 `data/append-v3-cand/excluded/`。

### 筛选规则（脚本 `eval/select_corpus_zh2.py`）

1. **中文纯度 ≥60%**（剥代码/URL/行内代码后 CJK 占自然语言的比例）——自动剔掉了 all-in-rag 的同名英文版（纯度 0%）。
2. **单篇 2–30 块**（llm-universe 的整章教程放宽到 60 块）：候选池里最大单篇曾达 **264 块**（Gemma3 部署教程），若全部保留会单篇占语料 13%、独占 top-5，故设上限。
3. **分源配额**：rag 320 / llmuni 300 / prompteng 80 / llmnote 400 / selfllm 260 / d2l 170，保证主题分布不被单一来源吞掉。

### 最终指标（实测）

| 指标 | v3（497 块） | v4（2000 块） |
|---|---|---|
| 文件数 | 80 | **172** |
| 块数 | 497 | **2000**（正好） |
| 总字符 | 14.0 万 | **59.6 万** |
| 自然语言中文占比 | 74.2% | **82.4%** |
| 单篇块数 | 中位 6 | 中位 8（2–49） |
| 高相似文档对（shingle >0.25） | 无 | **无** |
| >450 字段落 / >20 行代码块 | 0 / 0 | **0 / 0** |

### 已知代价

- **单篇 >10 块 66 篇**（最大 `llmnote-1.微调` 49 块）：中文教程本身是长章节，硬截断会破坏语义单元。单选上限已把极端值挡在库外。
- **控制组失效**：`llmnote`（大模型 agent 技术、幻觉来源与缓解）与 `rag-allin/llmuni` 覆盖了与 `data/raw` 相同的 RAG/Agent 知识，**同一事实现在有多篇文档都是正确答案**，"预期命中唯一 source"的口径在 2000 块语料上不再成立。详见 docs/eval.md 第八节。

## 第四轮扩充：2000 → 10000 块（2026-12-07）

索引 `data/index_v5.npz`（10000 块 / 672 篇 / 309 万字符）。本轮只做语料，未跑检索评测。

### 新增来源

| 来源 | 仓库 | 选中篇数 |
|---|---|---|
| 开源模型部署教程 | `datawhalechina/self-llm`（剩余部分） | 237（累计） |
| 动手学深度学习 | `d2l-ai/d2l-zh`（剩余章节） | 112（累计） |
| 数据结构与算法 | `krahets/hello-algo` | 80 |
| LLM 知识笔记 | `wdndev/llm_interview_note`（剩余） | 75（累计） |
| 强化学习教程 | `datawhalechina/easy-rl` | 15 |
| 大模型白皮书 | `datawhalechina/so-large-lm` | 15 |
| 吴恩达 Prompt 课程 | `datawhalechina/llm-cookbook` | 17 |
| 视觉/多模态 | `datawhalechina/vced` | 2 |
| 西瓜书公式推导 | `datawhalechina/pumpkin-book` | 1 |
| ms-swift 文档 | `modelscope/ms-swift` | 少量（部分路径 404，未补全） |

未成功：`PaddlePaddle/docs`（无 `docs/zh` 目录）、`huggingface/transformers` 中文目录（GitHub 树被截断 + contents API 返回空）。

### 本轮新做的两件事

1. **去重（此前只做抽检，这次做了全量）**：40 字符 shingle 两两比对，相似度 >30% 判为模板复用。实测命中 12 组真重复，最严重一组 **73%**——`selfllm-Qwen2-7B-Instruct-Lora微调` 与 `selfllm-Qwen2.5-Coder-Lora微调`（同一套 LoRA 步骤换模型名）。每组保留纯净度最高的一篇，其余移入 `data/append-dedup-excluded/`。
2. **清噪**：移除 21 个导航/说明文件（`README.md`、`_sidebar.md`、`SUMMARY.md` 等），这类文件是目录链接，检索到毫无价值。

### 最终指标（实测）

| 指标 | v4（2000 块） | v5（10000 块） |
|---|---|---|
| 文件数 | 172 | **672** |
| 块数 | 2000 | **10000**（正好） |
| 总字符 | 59.6 万 | **309 万** |
| 自然语言中文占比 | 82.4% | **75.8%** |
| 单篇块数 | 中位 8 | 中位约 10，最大 264 |
| 完全重复文档 | 无 | **无**（>30% 相似已剔除） |
| 残余重叠 | 无 | 最高 22%（模型部署教程的公共章节） |

### 已知代价

- **中文占比降到 75.8%**：self-llm / hello-algo / d2l 都是代码与命令密集的技术教程，即使正文是中文，拉丁字符（函数名、参数、命令）占比也高。仍在"中文为主"区间，但比 v4 低 6.6pp。
- **单篇最大 264 块**（`selfllm-Gemma3-01-gemma-3-4b-it-FastApi部署`），占语料 2.6%。10k 量级下单篇占比压力小于 2k 量级，接受。
- **残余 22% 重叠**：不同模型的部署教程共用"WebDemo 部署 / LoRA 微调"步骤，属"同主题不同对象"，非整段复制，保留。
- **numpy 全量检索的成本**：10000×512 的余弦计算约为 175 块时的 57 倍，README 里"top-5 <10ms"的说法需要重测后再引用（本轮未测）。
