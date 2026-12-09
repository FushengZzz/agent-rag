"""来源路由（P4 的下一步）：只在 query 指向产品文档时收窄到官方来源。

为什么需要路由而不是固定 filter：
  eval.md §16 实测——filter 在 gold 落在官方库的题上 +2.78pp，但在 gold 落在
  tutorial/note 的题上 R@1 直接归零（答案所在的 59% 语料被排除）。
  所以过滤必须由 query 决定，而不是全局开关。

路由规则（刻意保守）：
  只认产品/库名，不认通用词。"rag""记忆""切分"这种概念词两边的文档都有，过滤只会误伤。

跑法（自测）：
    .venv/Scripts/python.exe -m app.filters
"""
from __future__ import annotations

import re

# 官方文档覆盖的产品/库名（大小写不敏感）
PRODUCT_PATTERNS = [
    r"deepseek",
    r"fastapi",
    r"sentence[\s\-_]*transformers?",
    r"\bbge[\s\-_]?(small|base|large|m3)?\b",
    r"ms[\s\-_]*swift",
]

_PATTERNS = [re.compile(p, re.I) for p in PRODUCT_PATTERNS]
OFFICIAL_TYPES = ["official", "self"]
BOOST_TYPES = {"official", "self"}


def route(query: str) -> list[str] | None:
    """命中产品名 → 返回允许的 source_type 列表；否则 None（全库）。"""
    for pat in _PATTERNS:
        if pat.search(query):
            return list(OFFICIAL_TYPES)
    return None


def search_with_prior(query, vectors, chunks, k, alpha: float = 0.08, index_path=None):
    """给 official/self 的余弦分加 alpha（软先验，不排除任何块）。

    为什么是软先验而不是硬过滤：硬过滤在 gold 落在教程/笔记的题上会把答案清零（eval.md §16）；
    软先验只在分数接近时偏向权威来源——实测 alpha=0.08 时官方题 R@1 55.6→58.3%，
    分层题（gold 在 tutorial/note）完全不受损（eval.md §17）。
    """
    import numpy as np
    from app.embedding import encode_query
    from app.retrieve import search

    if not alpha:
        return search(query, vectors, chunks, k, index_path=index_path)
    qv = encode_query(query)
    scores = vectors @ qv
    if alpha:
        mask = np.array([c.get("source_type") in BOOST_TYPES for c in chunks])
        scores = scores + alpha * mask
    order = np.argsort(-scores)[:k]
    return [(chunks[i], float(scores[i])) for i in order]


if __name__ == "__main__":
    samples = [
        "deepseek-v4-pro 支持图像理解吗",
        "FastAPI 的 web 部分基于哪个库",
        "sentence-transformers 快速上手用什么模型",
        "RAG 切分粒度怎么定",
        "Agent 长期记忆需要哪些环节",
        "Qwen2.5-Coder 怎么部署",
    ]
    for s in samples:
        print(f"{'→ 收窄 official' if route(s) else '→ 全库':<18} {s}")
