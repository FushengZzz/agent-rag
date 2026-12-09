"""来源软先验：给 official/self 的向量分加一个小常数，而不是硬过滤。

为什么换成软先验：
  硬过滤在分层题上直接把答案清零（eval.md §16），query 路由又只在"本来就答对"的题上触发（§17）。
  软先验不排除任何块：官方块获得一点优势，但教程/笔记只要明显更相关仍能排上来。

扫 alpha（对已归一化的余弦分直接相加，量纲一致，因为都在 0–1 区间）：

跑法：
    .venv/Scripts/python.exe -m eval.exp_prior
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from app import bm25
from app.embedding import encode_query
from app.hybrid import rrf_merge
from app.retrieve import load_index

ALPHAS = [0.05, 0.08, 0.10, 0.15, 0.20, 0.30]
BOOST_TYPES = {"official", "self"}


def main() -> None:
    p = Path("data/index_v6.npz")
    vecs, chunks = load_index(p)
    bm25.build(p)
    stypes = np.array([c.get("source_type", "unknown") for c in chunks])
    boost_mask = np.isin(stypes, list(BOOST_TYPES))

    ref = {}
    for line in Path("data/chunks_v5.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            ref[r["chunk_id"]] = "".join(r["text"].split())

    def judge(q, hits):
        golds = set(q.get("gold_chunk_ids") or [q["gold_chunk_id"]])
        gt = {ref[g] for g in golds if g in ref}
        for i, (c, _) in enumerate(hits, 1):
            if c["chunk_id"] in golds or "".join(c["text"].split()) in gt:
                return i
        return 0

    sets = {
        "官方 72": [json.loads(l) for l in Path("eval/questions_synth4.jsonl").read_text(encoding="utf-8").splitlines()
                   if l.strip() and not json.loads(l).get("excluded")],
        "分层 20": [json.loads(l) for l in Path("eval/questions_strat.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()],
    }

    # 预计算：每题向量分 + BM25 排名（与 alpha 无关）
    pre = {}
    for sname, qs in sets.items():
        pre[sname] = []
        for q in qs:
            qv = encode_query(q["question"])
            pre[sname].append((q, vecs @ qv, bm25.search(q["question"], 50, p)))

    print("| alpha | 官方 72 R@1 | 官方 72 R@5 | 分层 20 R@1 | 分层 20 R@5 |")
    print("|---|---|---|---|---|")
    for alpha in ALPHAS:
        cells = []
        for sname in sets:
            r1 = r5 = 0
            for q, scores, b in pre[sname]:
                s = scores + alpha * boost_mask
                order = np.argsort(-s)[:50]
                v = [(chunks[i], float(s[i])) for i in order]
                rank = judge(q, rrf_merge([v, b], top_k=20))
                r1 += rank == 1
                r5 += 1 <= rank <= 5
            n = len(pre[sname])
            cells += [f"{100*r1/n:.1f}%", f"{100*r5/n:.1f}%"]
        print(f"| {alpha} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
