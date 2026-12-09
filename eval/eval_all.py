"""合并口径：旧 72 题 + 新 120 题 = 192 题，同一套配置复算。

为什么要合并报：单看新集会有"专挑难题"的质疑（新集刻意避开字面泄漏），
单看旧集又有泄漏质疑。两套都报 + 合并报，是最稳的写法。

跑法：.venv/Scripts/python.exe -m eval.eval_all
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
from app.retrieve import load_index
from eval.golds import hit_gold, load_gold_texts
from eval.stats import mcnemar_exact, wilson_ci

P = Path("data/index_v6.npz")
T = 0.75
FILES = [("old", "eval/questions_synth4.jsonl"), ("new", "eval/questions_more.jsonl")]


def load(path: str) -> list[dict]:
    rows = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    return [q for q in rows if not q.get("excluded")]


def main() -> None:
    vecs, chunks = load_index(P)
    bm25.build(P)
    mask = np.array([c.get("source_type") in BOOST_TYPES for c in chunks])
    gt = load_gold_texts("data/chunks_v5.jsonl")

    def rank(q, hits):
        golds = set(q.get("gold_chunk_ids") or [q["gold_chunk_id"]])
        for i, (c, _) in enumerate(hits, 1):
            if hit_gold(c, golds, gt):
                return i
        return 0

    buckets: dict[str, list[dict]] = defaultdict(list)
    for tag, path in FILES:
        qs = load(path)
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
            r = {"vector": rank(q, v20), "rrf": rank(q, fused), "full": rank(q, final)}
            buckets[tag].append(r)
            buckets["all"].append(r)
        print(f"{tag}: {len(qs)} 题")

    print("\n| 题集 | n | 纯向量 R@1 | RRF R@1 | 全栈 R@1 | 全栈 R@5 | 全栈 vs 向量 |")
    print("|---|---|---|---|---|---|---|")
    for tag in ("old", "new", "all"):
        rs = buckets[tag]
        n = len(rs)
        k = lambda cfg: sum(1 for r in rs if r[cfg] == 1)
        k5 = sum(1 for r in rs if 1 <= r["full"] <= 5)
        lo, hi = wilson_ci(k("full"), n)
        n01, n10, p = mcnemar_exact([r["vector"] == 1 for r in rs], [r["full"] == 1 for r in rs])
        print(f"| {tag} | {n} | {100*k('vector')/n:.1f}% | {100*k('rrf')/n:.1f}% | "
              f"**{100*k('full')/n:.1f}%** [{100*lo:.1f},{100*hi:.1f}] | {100*k5/n:.1f}% | +{n01}/-{n10} p={p:.1e} |")

    # 分来源类型（合并集）
    by_type = defaultdict(list)
    for tag, path in FILES:
        for q in load(path):
            pass
    print("\n（分类型需重算，见 eval_more 输出）")


if __name__ == "__main__":
    main()
