"""探针：如果精排能看到融合 top-20（而不是现在的 top-5），R@5 会变成多少。

背景（eval.md §29 + 本次诊断）：RRF 分支里 `hits = rrf_merge(..., top_k=5)` 之后才调精排，
所以精排只在 5 条里重排，`rerank.RECALL_N=20` 在 RRF 路径上根本没生效。
而 47 题里有 6 题 gold 在融合 6–20 名——这部分现在精排永远看不到。

本脚本离线复现：融合 top-20 → cross-encoder 重排 → 看 gold 是否进 top-5。
不调 LLM，纯本地，可复现。

跑法：
    AGENT_INDEX=data/index_v6.npz AGENT_PRIOR=0.08 \
    .venv/Scripts/python.exe -m eval.rerank20_probe
"""
from __future__ import annotations

import json
from pathlib import Path

from app import bm25
from app.filters import search_with_prior
from app.hybrid import rrf_merge
from app.rerank import rerank
from app.retrieve import load_index
from eval.golds import load_gold_texts, norm

INDEX = Path("data/index_v6.npz")
QSET = Path("eval/questions_l2_hard47.jsonl")


def rank_of(hits, gold_id, gt):
    for i, (c, _) in enumerate(hits, 1):
        if c["chunk_id"] == gold_id or (gt and norm(c["text"]) == gt):
            return i
    return None


def main() -> None:
    qs = [json.loads(l) for l in QSET.read_text(encoding="utf-8").splitlines() if l.strip()]
    gt = load_gold_texts("data/chunks_v6.jsonl")
    vectors, chunks = load_index(INDEX)
    base5 = after20 = 0
    detail = []
    for q in qs:
        vec = search_with_prior(q["question"], vectors, chunks, 20, alpha=0.08, index_path=INDEX)
        bm = bm25.search(q["question"], 20, INDEX)
        fused = rrf_merge([vec, bm], top_k=20)
        r_base = rank_of(fused, q["gold_chunk_id"], gt.get(q["gold_chunk_id"]))
        base5 += bool(r_base and r_base <= 5)
        top20 = rerank(q["question"], fused, 5)
        r_new = rank_of(top20, q["gold_chunk_id"], gt.get(q["gold_chunk_id"]))
        after20 += bool(r_new)
        if (r_base or 99) > 5 and r_new:
            detail.append(f"{q['id']} 融合第 {r_base} 名 -> 精排后第 {r_new} 名")
    print(f"融合 top-5 直接进上下文: {base5}/47 = {100*base5/47:.1f}%")
    print(f"融合 top-20 精排后取 5 : {after20}/47 = {100*after20/47:.1f}%")
    print("新救回的题：")
    for d in detail:
        print("  ", d)


if __name__ == "__main__":
    main()
