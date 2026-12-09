"""在新扩题集（120 题，按来源分层、低字面泄漏）上复算主结论。

看点：如果 RRF+精排的收益在"不抄原文"的题上仍然成立，说明之前的结论不是靠字面匹配撑的。

跑法：.venv/Scripts/python.exe -m eval.eval_more
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from app import bm25
from app.filters import BOOST_TYPES
from app.hybrid import rrf_merge
from app.rerank import rerank
from app.embedding import encode_query
from app.retrieve import load_index, search
from eval.golds import hit_gold, load_gold_texts
from eval.stats import mcnemar_exact, wilson_ci

P = Path("data/index_v6.npz")
QS = Path("eval/questions_more.jsonl")
T = 0.75


def main() -> None:
    vecs, chunks = load_index(P)
    bm25.build(P)
    mask = np.array([c.get("source_type") in BOOST_TYPES for c in chunks])
    gt = load_gold_texts("data/chunks_v5.jsonl")
    qs = [json.loads(l) for l in QS.read_text(encoding="utf-8").splitlines() if l.strip()]
    qs = [q for q in qs if not q.get("excluded")]

    def rank(q, hits):
        golds = set(q.get("gold_chunk_ids") or [q["gold_chunk_id"]])
        for i, (c, _) in enumerate(hits, 1):
            if hit_gold(c, golds, gt):
                return i
        return 0

    per_type = defaultdict(list)
    rows = []
    for q in qs:
        qv = encode_query(q["question"])
        s = vecs @ qv
        s2 = s + 0.08 * mask
        v20 = [(chunks[i], float(s[i])) for i in np.argsort(-s)[:20]]
        v50 = [(chunks[i], float(s2[i])) for i in np.argsort(-s2)[:50]]
        b50 = bm25.search(q["question"], 50, P)
        fused = rrf_merge([v50, b50], top_k=20)
        conf = float(s.max())
        final = fused[:5] if conf >= T else rerank(q["question"], fused, top_k=5)
        vec_rr = rerank(q["question"], v20, top_k=5)

        r = {
            "vector": rank(q, v20),
            "vector_rerank": rank(q, vec_rr),
            "rrf": rank(q, fused),
            "full": rank(q, final),
        }
        rows.append(r)
        per_type[q["source_type"]].append(r)

    n = len(rows)
    print(f"新题集 n={n}（按类型 {dict((k, len(v)) for k, v in per_type.items())}）\n")
    print("| 配置 | R@1 | 95%CI | R@5 |")
    print("|---|---|---|---|")
    ok = {}
    for cfg, label in (("vector", "纯向量"), ("vector_rerank", "向量+精排"), ("rrf", "RRF"), ("full", "RRF+先验+精排")):
        k1 = sum(1 for r in rows if r[cfg] == 1)
        k5 = sum(1 for r in rows if 1 <= r[cfg] <= 5)
        lo, hi = wilson_ci(k1, n)
        ok[cfg] = [r[cfg] == 1 for r in rows]
        print(f"| {label} | {100*k1/n:.1f}% | [{100*lo:.1f}, {100*hi:.1f}] | {100*k5/n:.1f}% |")

    print("\n配对 McNemar（vs 纯向量）：")
    for cfg in ("vector_rerank", "rrf", "full"):
        n01, n10, p = mcnemar_exact(ok["vector"], ok[cfg])
        print(f"  vector -> {cfg}: +{n01}/-{n10}, p={p:.2e}")

    print("\n按来源类型（R@1：向量 / RRF / 全栈）：")
    for st, rs in per_type.items():
        m = len(rs)
        f = lambda cfg: 100 * sum(1 for r in rs if r[cfg] == 1) / m
        print(f"  {st:<9}(n={m:>3})  {f('vector'):>5.1f}% / {f('rrf'):>5.1f}% / {f('full'):>5.1f}%")


if __name__ == "__main__":
    main()
