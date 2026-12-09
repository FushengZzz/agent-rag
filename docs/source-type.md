# source_type 标注（P1 产出）

> 2026-12-07。脚本 `eval/tag_source_type.py`，写回 `data/chunks_v5.jsonl`（备份 `.bak`），行序与块数不变。

## 为什么按前缀、不用 LLM

672 篇全部由本项目抓取脚本命名，前缀与来源一一对应，规则可 100% 覆盖且可复现；LLM 打标慢且不可重复。唯一需要特殊处理的是 `rag-faq.md`（也以 `rag` 开头但不是 rag-allin），用精确文件名表覆盖。

## 五级定义（priority 越小越权威）

| source_type | priority | 来源 | 篇数 | 块数 | 占比 |
|---|---|---|---|---|---|
| `official` | 1 | DeepSeek 官方文档 / FastAPI 中文文档 / sentence-transformers README | 78 | 490 | 4.9% |
| `self` | 1 | 本项目自造评测语料（`data/raw`） | 2 | 7 | 0.1% |
| `textbook` | 2 | d2l / hello-algo / pumpkin-book / easy-rl / so-large-lm | 223 | 3609 | 36.1% |
| `tutorial` | 3 | self-llm 部署教程 / llm-cookbook | 254 | 3425 | 34.3% |
| `note` | 4 | llm_interview_note / rag-allin / llm-universe / prompt_engineering / vced | 115 | 2469 | 24.7% |

前缀映射见脚本 `PREFIX` 表；未匹配 0 篇。

## 这个分布本身就是一个发现

**官方文档只占 4.9%（490 块），二手笔记 + 部署教程占 59%。** 这直接解释了 C 类"来源污染"：

- 用户问 DeepSeek 的模型名、参数范围，库里 95% 的块是教材/教程/笔记，它们语义相近、且经常**讲同一件事的不同版本**（V3.2 vs deepseek-flash、300–800 vs 200/10 vs 500/50）；
- 纯向量检索没有任何机制表达"官方优先"，于是官方块被稀释。

**P4 的实验分组因此确定**：

| 配置 | 候选块 | 占比 |
|---|---|---|
| 全库（基线） | 10000 | 100% |
| `source_type in (official, self, textbook)` | 4106 | 41.1% |
| `source_type in (official, self)` | 497 | 5.0% |

第二组是最激进的"只信权威"，用来测"过滤掉 59% 的块，答案会不会更准"；第三组块太少（497），只作参考不作结论——**这也要如实写**，不能因为 497 块跑出好看数字就采用。

## 验收

- [x] 覆盖率 100%（10000/10000）
- [x] 抽检 30 篇（每类 6 篇）类型与内容一致
- [x] 写盘后行序、块数自检通过（首块 `agent-patterns.md#0`、末块不变）
