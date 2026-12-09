"""cross-encoder 精排：向量召回 N 条 → 交叉编码器重排 → 取 top-k。"""

import numpy as np
from app.embedding import get_reranker

RECALL_N = 20        # 向量先召多少条
# 喂给 reranker 的文本截断长度。
# 语料块长：中位 331、p99 465、max 901 字。取 300 会截掉 57% 的块——
# H45 的答案句在第 361 字，精排看不到，gold 从第 4 名掉到 13 名被淘汰（eval.md §32）。
# 故默认改为 1000（等于全文）；CrossEncoder max_length=512 token 仍会截，但覆盖 p99。
MAX_DOC_CHARS = int(__import__("os").getenv("RERANK_MAX_CHARS", "1000"))

def rerank(query: str, candidates: list[tuple[dict, float]], top_k: int = 5) -> list[tuple[dict, float]]:
    """对候选重排。

    candidates: [(chunk_dict, 向量分数), ...]，来自向量召回
    返回: [(chunk_dict, rerank_score), ...]，按 rerank 分数降序、取 top_k

    TODO(你): 实现。要点：
      - pairs = [(query, c["text"][:MAX_DOC_CHARS]) for c, _ in candidates]
      - scores = get_reranker().predict(pairs)
      - 按 scores 降序取前 top_k
      - **query 不要加 BGE 的指令前缀**：cross-encoder 与前缀无关，
        加了反而偏；但向量召回那一步仍然要加——两种模型规则不同，别混
    """
    if not candidates:
        return []

    # 构造 (query, doc) 对， 截断过长的 doc 文本
    pairs= [(query, c["text"][:MAX_DOC_CHARS]) for c, _ in candidates]

    # 用 Cross-Encoder 打分
    scores= get_reranker().predict(pairs)

    # 将新分数与原始 chunk 匹配
    rescored = [(c, float(s)) for (c,_),s in zip(candidates,scores)]

    # 按照 rerank 分数降序排序 取 top-k
    rescored.sort(key=lambda x:x[1], reverse=True)
    return rescored[:top_k]