"""规模曲线：同一个 eval 集在四档语料上跑 向量 / RRF / RRF+rerank。

为什么要重跑而不是抄旧数：
  1. 旧的 R@1 是"整串 key 匹配"口径算的，现在是"chunk_id 或正文"口径；
  2. 四档语料的 chunks 不同（v6 去过重），只抄数字会得出错误结论。

跑法：
    .venv/Scripts/python.exe -m eval.scale_curve
产物：docs/eval.md §15 的表格（直接复制输出）
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from app import bm25
from app.hybrid import rrf_merge
from app.rerank import rerank
from app.retrieve import load_index, search

GOLD_REF = Path("data/chunks_v5.jsonl")


def load_qs(path: Path) -> list[dict]:
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    return [q for q in rows if q.get("group") == "synth" and not q.get("excluded")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--indexes", nargs="+",
                    default=["data/index_v2.npz", "data/index_v3.npz",
                             "data/index_v4.npz", "data/index_v6.npz"])
    ap.add_argument("--rerank", action="store_true", help="是否跑 rerank 一档（慢）")
    a = ap.parse_args()

    qs = load_qs(Path("eval/questions_synth4.jsonl"))
    ref = {}
    for line in GOLD_REF.read_text(encoding="utf-8").splitlines():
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

    print("| 语料 | 块数 | 向量 R@1 | RRF R@1 | 向量 R@5 | RRF R@5 |" + (" RRF+rerank R@1 |" if a.rerank else ""))
    print("|---|---|---|---|---|---|" + ("---|" if a.rerank else ""))
    for idx in a.indexes:
        p = Path(idx)
        vecs, chunks = load_index(p)
        bm25.build(p)
        r_vec, r_rrf, r_rr5, r_rr20, r_full = [], [], [], [], []
        for q in qs:
            v = search(q["question"], vecs, chunks, 50, use_cache=False, index_path=p)
            b = bm25.search(q["question"], 50, p)
            fused = rrf_merge([v, b], top_k=20)
            r_vec.append(judge(q, v[:20]))
            r_rrf.append(judge(q, fused))
            r_rr5.append(judge(q, v[:5]))
            r_rr20.append(judge(q, fused[:5]))
            if a.rerank:
                r_full.append(judge(q, rerank(q["question"], fused, top_k=5)))
        n = len(qs)
        pct = lambda xs: f"{100*sum(1 for x in xs if x == 1)/n:.2f}%"
        hit5 = lambda xs: f"{100*sum(1 for x in xs if 1 <= x <= 5)/n:.2f}%"
        row = f"| {p.name} | {len(chunks)} | {pct(r_vec)} | {pct(r_rrf)} | {hit5(r_rr5)} | {hit5(r_rr20)} |"
        if a.rerank:
            row += f" {hit5(r_full)} |".replace("%", "%", 1) if False else f" {100*sum(1 for x in r_full if x==1)/n:.2f}% |"
        print(row)
        if a.rerank:
            print(f"<!-- {p.name}: RRF+rerank R@5 = {hit5(r_full)} -->")


if __name__ == "__main__":
    main()
