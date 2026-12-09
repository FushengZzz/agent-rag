"""P4 下一步：query 路由 vs 固定 filter vs 全库，在两套题上同时验证。

判据：路由必须在官方题上接近 mid 的收益，同时在分层题上不塌（≥ full −1pp）。

跑法：
    .venv/Scripts/python.exe -m eval.exp_filter_route
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from app import bm25
from app.filters import route
from app.hybrid import rrf_merge
from app.retrieve import load_index, search

CONFIGS = {
    "full": "全库",
    "mid": "固定 official+self+textbook",
    "routes": "query 路由（命中产品名才收窄到 official+self）",
}


def main() -> None:
    p = Path("data/index_v6.npz")
    vecs, chunks = load_index(p)
    bm25.build(p)
    stypes = np.array([c.get("source_type", "unknown") for c in chunks])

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

    for sname, qs in sets.items():
        print(f"\n### {sname}（n={len(qs)}）")
        print("| 策略 | 收窄题数 | RRF R@1 | RRF R@5 |")
        print("|---|---|---|---|")
        for cname in CONFIGS:
            r1 = r5 = narrowed = 0
            for q in qs:
                if cname == "full":
                    allow = None
                elif cname == "mid":
                    allow = {"official", "self", "textbook"}
                else:
                    allow = set(route(q["question"])) if route(q["question"]) else None
                if allow:
                    narrowed += 1
                    keep = np.isin(stypes, list(allow))
                    idx = np.where(keep)[0]
                    sv, sc = vecs[idx], [chunks[i] for i in idx]
                    ids = {c["chunk_id"] for c in sc}
                    b = [(c, s) for c, s in bm25.search(q["question"], 50, p) if c["chunk_id"] in ids]
                else:
                    sv, sc = vecs, chunks
                    b = bm25.search(q["question"], 50, p)
                v = search(q["question"], sv, sc, 50, use_cache=False)
                rank = judge(q, rrf_merge([v, b], top_k=20))
                r1 += rank == 1
                r5 += 1 <= rank <= 5
            n = len(qs)
            print(f"| {CONFIGS[cname]} | {narrowed}/{n} | {100*r1/n:.1f}% | {100*r5/n:.1f}% |")


if __name__ == "__main__":
    main()
