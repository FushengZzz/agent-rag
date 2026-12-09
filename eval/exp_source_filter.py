"""方案 B 可行性实验：给 search_docs 加 source 过滤。

两种实现：
  A 后置过滤：全局向量+BM25 融合 top-20 → 只留该文档的块 → 取 top-k
  B 前置限定：只在该文档的块上打分（向量 mask + 文档内 BM25）→ RRF → top-k

关注三件事：
  1. gold 排名（文档内问题能不能被召回）
  2. 文档外问题（该文档没有答案）的分数是否有区分度
  3. 延迟

跑法：
    AGENT_INDEX=data/index_v6.npz .venv/Scripts/python.exe -m eval.exp_source_filter
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from app import bm25
from app.embedding import encode_query
from app.filters import search_with_prior
from app.hybrid import rrf_merge
from app.retrieve import load_index
from app.rerank import rerank

INDEX = Path("data/index_v6.npz")
GEMMA = "selfllm-Gemma3-01-gemma-3-4b-it-FastApi-部署调用.md"
SAFETY = "deepseek-safety.md"

# (query, doc, gold_chunk_id 或 None 表示该文档里没有答案)
CASES = [
    ("04 多张图片混合的请求怎么写", GEMMA, GEMMA + "#139"),
    ("环境准备里 python 和 cuda 版本是多少", GEMMA, GEMMA + "#0"),
    ("api 部署的启动命令是什么", GEMMA, GEMMA + "#4"),
    ("多张图片那一节的请求体示例", GEMMA, GEMMA + "#139"),
    ("安全审核的 Token 记在哪个字段", SAFETY, SAFETY + "#6"),
    ("审核未通过返回什么错误", SAFETY, SAFETY + "#1"),
    # 文档外问题：文档里没有答案
    ("这个文档讲了怎么用 K8s 部署吗", GEMMA, None),
    ("这个文档有讲 RLHF 训练吗", SAFETY, None),
]


from app.bm25 import tokenize as toks


def main() -> None:
    V, C = load_index(INDEX)
    BM_CACHE = {}
    src2idx = {}
    for i, c in enumerate(C):
        src2idx.setdefault(c["source"], []).append(i)

    print(f"{'query':38} {'doc':10} {'A(后置)':>8} {'B(前置)':>8} {'B秒':>6}")
    for q, doc, gold in CASES:
        idx = src2idx[doc]
        gid = gold.split("#")[-1] if gold else None

        # A 后置过滤
        t0 = time.perf_counter()
        v = search_with_prior(q, V, C, 50, alpha=0.08, index_path=INDEX)
        b = bm25.search(q, 50, INDEX)
        fused = rrf_merge([v, b], top_k=20)
        kept = [(c, s) for c, s in fused if c["source"] == doc][:5]
        a_ids = [c["chunk_id"].split("#")[-1] for c, _ in kept]
        a_rank = a_ids.index(gid) + 1 if gid and gid in a_ids else None

        # B 前置限定
        texts = [C[i]["text"] for i in idx]
        if doc not in BM_CACHE:
            BM_CACHE[doc] = BM25Okapi([toks(t) for t in texts])
        bsc = BM_CACHE[doc].get_scores(toks(q))
        qv = encode_query(q)
        vsc = V[idx] @ qv
        # 与全局同口径：向量带先验（official/self +alpha），这里文档内全部同类，略去
        vlist = [(C[i], float(vsc[j])) for j, i in enumerate(idx)]
        blist = [(C[i], float(bsc[j])) for j, i in enumerate(idx)]
        vlist.sort(key=lambda x: -x[1]); blist.sort(key=lambda x: -x[1])
        fused_b = rrf_merge([vlist[:50], blist[:50]], top_k=5)
        b_ids = [c["chunk_id"].split("#")[-1] for c, _ in fused_b]
        b_rank = b_ids.index(gid) + 1 if gid and gid in b_ids else None
        t1 = time.perf_counter()
        # 缓存已热，再算一次（近似线上第二次调用）
        bsc2 = BM_CACHE[doc].get_scores(toks(q))
        vsc2 = V[idx] @ encode_query(q)
        dt2 = (time.perf_counter() - t1) * 1000
        rr = rerank(q, fused_b, 3)
        dt = (time.perf_counter() - t0) * 1000

        print(f"{q[:36]:38} {doc[:8]:10} {str(a_rank):>8} {str(b_rank):>8} {dt:6.0f}  热路径{dt2:5.0f}ms 精排top1={rr[0][1]:.3f}")
        if gold is None:
            b_top = float((V[idx] @ encode_query(q)).max()) if idx else 0.0
            print(f"    负例：B 最高余弦 {b_top:.3f}  BM25 {max(bsc):.3f}  返回块 {b_ids[:3]}")

    # 全量：全局 top-50 里该文档占几块（后置过滤的天花板）
    print("\n全局 top-50 中目标文档的块数（后置过滤天花板）：")
    for q, doc, gold in CASES:
        v = search_with_prior(q, V, C, 50, alpha=0.08, index_path=INDEX)
        n = sum(1 for c, _ in v if c["source"] == doc)
        print(f"  {q[:30]:32} {doc[:10]:12} {n}/50")


if __name__ == "__main__":
    main()
