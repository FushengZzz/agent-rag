"""E4 归因表：同一脚本、同一口径，把每一格的贡献算清楚。

七格：向量 / 向量+精排 / BM25 / BM25+精排 / RRF / RRF+精排 / RRF+先验+精排
同时输出逐题翻转（McNemar 用），方便判断差异是否显著。

跑法：
    .venv/Scripts/python.exe -m eval.attribution
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from app import bm25
from app.filters import BOOST_TYPES
from app.hybrid import rrf_merge
from app.rerank import rerank
from app.embedding import encode_query
from app.retrieve import load_index, search
from eval.stats import mcnemar_exact, wilson_ci

P = Path("data/index_v6.npz")
CONFIGS = ["vector", "vector_rerank", "bm25", "bm25_rerank", "rrf", "rrf_rerank", "rrf_prior_rerank"]


def main() -> None:
    vecs, chunks = load_index(P)
    bm25.build(P)
    mask = np.array([c.get("source_type") in BOOST_TYPES for c in chunks])
    from eval.golds import load_gold_texts
    ref = load_gold_texts("data/chunks_v5.jsonl")   # 归一化，配合"去重后按正文匹配"
    qs = [json.loads(l) for l in Path("eval/questions_synth4.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    qs = [q for q in qs if not q.get("excluded")]

    def rank(q, hits):
        golds = set(q.get("gold_chunk_ids") or [q["gold_chunk_id"]])
        gt = {ref[g] for g in golds if g in ref}
        for i, (c, _) in enumerate(hits, 1):
            if c["chunk_id"] in golds or "".join(c["text"].split()) in gt:
                return i
        return 0

    hits_by_config = {c: [] for c in CONFIGS}
    for q in qs:
        qv = encode_query(q["question"])
        s = vecs @ qv
        v20 = [(chunks[i], float(s[i])) for i in np.argsort(-s)[:20]]
        v50 = [(chunks[i], float(s[i])) for i in np.argsort(-s)[:50]]
        s2 = s + 0.08 * mask
        v50p = [(chunks[i], float(s2[i])) for i in np.argsort(-s2)[:50]]
        b20 = bm25.search(q["question"], 20, P)
        b50 = bm25.search(q["question"], 50, P)

        hits_by_config["vector"].append(v20)
        hits_by_config["vector_rerank"].append(rerank(q["question"], v20, top_k=5))
        hits_by_config["bm25"].append(b20)
        hits_by_config["bm25_rerank"].append(rerank(q["question"], b20, top_k=5))
        fused = rrf_merge([v50, b50], top_k=20)
        hits_by_config["rrf"].append(fused)
        hits_by_config["rrf_rerank"].append(rerank(q["question"], fused, top_k=5))
        fused_p = rrf_merge([v50p, b50], top_k=20)
        hits_by_config["rrf_prior_rerank"].append(rerank(q["question"], fused_p, top_k=5))

    print("| 配置 | R@1 | 95%CI | R@5 |")
    print("|---|---|---|---|")
    ok = {}
    for c in CONFIGS:
        ranks = [rank(q, h) for q, h in zip(qs, hits_by_config[c])]
        n = len(ranks)
        k1 = sum(1 for r in ranks if r == 1)
        lo, hi = wilson_ci(k1, n)
        ok[c] = [r == 1 for r in ranks]
        print(f"| {c} | {100*k1/n:.2f}% | [{100*lo:.1f}, {100*hi:.1f}] | {100*sum(1 for r in ranks if 1<=r<=5)/n:.2f}% |")

    print("\n配对翻转（McNemar 精确二项）：")
    pairs = [("vector", "rrf"), ("vector", "vector_rerank"), ("bm25", "bm25_rerank"),
             ("rrf", "rrf_rerank"), ("vector", "rrf_prior_rerank"), ("rrf_prior_rerank", "rrf_rerank")]
    for a, b in pairs:
        n01, n10, p = mcnemar_exact(ok[a], ok[b])
        print(f"  {a} -> {b}: +{n01}/-{n10}, p={p:.4f}")


if __name__ == "__main__":
    main()
