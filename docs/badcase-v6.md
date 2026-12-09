# v6 失败题固定表（默认链路：RRF+先验+条件精排 T=0.75）

> 由 `eval/golds.py` 的统一判定生成（chunk_id 或归一化正文命中）。R@5 未命中即失败。

> 共 **6** 题失败（n=72）。

| 题号 | 问题 | gold | 期望来源 | top-1 实际 | 向量名次 | top-1 余弦 |
|---|---|---|---|---|---|---|
| S008 | 创建聊天补全请求时哪个字段是必填的？ | deepseek-api-create-chat-completion.md#3 | deepseek-api-create-chat-completion.md | deepseek-api-create-completion.md#3 | 未进 | 0.602 |
| S023 | 怎样让 DeepSeek 补全代码时在代码块结束处停下？ | deepseek-chat-prefix-completion.md#3 | deepseek-chat-prefix-completion.md | deepseek-fim-completion.md#3 | 未进 | 0.651 |
| S024 | 调用 DeepSeek 接口时怎样启用联网搜索工具？ | deepseek-conversation-title.md#1 | deepseek-conversation-title.md | deepseek-web-tools.md#0 | 17 | 0.806 |
| S025 | 调用 DeepSeek 接口时响应里的标题字段在哪看？ | deepseek-conversation-title.md#3 | deepseek-conversation-title.md | deepseek-anthropic-api.md#5 | 3 | 0.669 |
| S058 | 响应状态为什么显示未完成且原因是内容过滤？ | deepseek-safety.md#3 | deepseek-safety.md | deepseek-web-tools.md#9 | 未进 | 0.616 |
| S061 | DeepSeek 的搜索工具和抓取工具分别调用哪个地址？ | deepseek-search.md#1 | deepseek-search.md | deepseek-web-tools.md#0 | 未进 | 0.733 |

## 失败类型（6/72，全部是"官方文档内部竞争"）

| 类型 | 题号 | 机制 |
|---|---|---|
| 同族接口混淆 | S008、S023 | `create-chat-completion` vs `create-completion`、`chat-prefix-completion` vs `fim-completion`——同一家产品两套近似接口，块内容高度相似 |
| 主题交叉抢占 | S024、S025、S061 | `conversation-title` / `search` 的内容被 `web-tools`、`anthropic-api` 抢位：后者篇幅更大、措辞更通用 |
| 合规段落分散 | S058 | safety 的"内容过滤"段与 web-tools 的引用/状态段语义接近 |

**关键结论：6 个失败全部发生在官方文档内部，没有一个是"被二手笔记抢位"。**
这与 §16 的 filter 反证一致——来源过滤解决不了剩下的问题；剩下的需要的是**文档内/文档间的细粒度区分**（更长上下文、接口族归一化），属于下一阶段的事。

**与 §16 分层的对照**：分层题（gold 在 tutorial/note）在主链路上 R@1 已到 50%、R@5 75%，
而官方题的 6 个失败都是"差一点"（gold 多在 top-10）。两类失败的成因不同，不能用同一个手段治。
