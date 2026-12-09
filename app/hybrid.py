"""混合检索：向量 + BM25，用 RRF 融合。

**为什么 RRF（Reciprocal Rank Fusion），不用加权求和**：
  余弦分在 0–1，BM25 分无上界（示例里 9.7–10.8），量纲不可比。加权必须先归一化再调权重，
  而权重是对 72 道题调出来的——那是过拟合。
  RRF 只看名次：score(d) = Σ 1/(k + rank)，k=60，零调参、对量纲不敏感。

**代价（要能说出来）**：丢掉了"分差"信息——向量第一名领先很多、与险胜，在 RRF 里同权。
  若实测 R@1 反而下降，改"路由式混合"：只在 query 含型号/专有名词时启用 BM25。

跑法：
    .venv/Scripts/python.exe -m app.hybrid
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from app import bm25
from app.retrieve import load_index, search

RRF_K = 60


def rrf_merge(
    ranked_lists: list[list[tuple[dict, float]]],
    k: int = RRF_K,
    top_k: int = 20,
) -> list[tuple[dict, float]]:
    """多路结果融合。输入是按分数降序的若干列表，输出按 RRF 分降序。

    rank 从 1 开始；同一路内重复的 chunk_id 只算一次（取首次出现）。
    """
    fused: dict[str, float] = {}
    by_id: dict[str, dict] = {}
    for hits in ranked_lists:
        seen: set[str] = set()
        for rank, (chunk, _) in enumerate(hits, 1):
            cid = chunk["chunk_id"]
            if cid in seen:
                continue
            seen.add(cid)
            by_id[cid] = chunk
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (k + rank)
    order = sorted(fused.items(), key=lambda kv: -kv[1])[:top_k]
    return [(by_id[cid], score) for cid, score in order]


def hybrid_search(
    query: str,
    top_k: int = 20,
    index_path: Path = Path("data/index_v5.npz"),
    recall_n: int = 50,
) -> list[tuple[dict, float]]:
    """向量取 recall_n 条 + BM25 取 recall_n 条 → RRF → top_k。"""
    vectors, chunks = load_index(index_path)
    vec_hits = search(query, vectors, chunks, recall_n, use_cache=False, index_path=index_path)
    bm_hits = bm25.search(query, recall_n, index_path)
    return rrf_merge([vec_hits, bm_hits], top_k=top_k)


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        q = " ".join(sys.argv[1:])
    else:
        q = "Qwen2.5-Coder 怎么部署"
    vec_hits = []
    for ch, sc in hybrid_search(q, 10):
        print(f"  rrf={sc:.5f}  {ch['chunk_id']}")
