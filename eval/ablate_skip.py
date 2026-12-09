"""消融实测：开启跳过（T=0.75）vs 全量精排——命中率与检索时延。

只测检索段（编码 + 双路召回 + RRF + 精排），不含 LLM。
跑法：.venv/Scripts/python.exe -m eval.ablate_skip
"""
from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

import numpy as np

from app import bm25
from app.filters import BOOST_TYPES
from app.hybrid import rrf_merge
from app.rerank import rerank
from app.embedding import encode_query
from app.retrieve import load_index
from eval.golds import hit_gold, load_gold_texts

P = Path("data/index_v6.npz")
T = 0.75


def main() -> None:
    vecs, chunks = load_index(P)
    bm25.build(P)
    mask = np.array([c.get("source_type") in BOOST_TYPES for c in chunks])
    gt = load_gold_texts("data/chunks_v5.jsonl")
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default="eval/questions_synth4.jsonl,eval/questions_more.jsonl")
    args = ap.parse_args()
    qs = []
    for path in args.questions.split(","):
        rows = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
        qs += [q for q in rows if not q.get("excluded")]

    def rank(q, hits):
        golds = set(q.get("gold_chunk_ids") or [q["gold_chunk_id"]])
        for i, (c, _) in enumerate(hits, 1):
            if hit_gold(c, golds, gt):
                return i
        return 0

    # 预热（加载精排模型、JIT/缓存）
    for q in qs[:3]:
        fused = rrf_merge([[(chunks[i], 0.0) for i in np.argsort(-(vecs @ encode_query(q["question"])))[:50]],
                           bm25.search(q["question"], 50, P)], top_k=20)
        rerank(q["question"], fused, top_k=5)

    # 两趟分别计时，避免"先精排后判断"把成本算进跳过路径
    def pipeline(q, gate: bool):
        t0 = time.perf_counter()
        qv = encode_query(q["question"])
        s = vecs @ qv
        conf = float(s.max())
        s2 = s + 0.08 * mask
        v = [(chunks[i], float(s2[i])) for i in np.argsort(-s2)[:50]]
        b = bm25.search(q["question"], 50, P)
        fused = rrf_merge([v, b], top_k=20)
        skipped = gate and conf >= T
        hits = fused[:5] if skipped else rerank(q["question"], fused, top_k=5)
        return hits, (time.perf_counter() - t0) * 1000, skipped, conf

    gated_res, full_res = [], []
    for q in qs:
        hits, ms_g, skipped, conf = pipeline(q, gate=True)
        gated_res.append((hits, ms_g, skipped, conf))
    for q in qs:
        hits, ms_f, _, _ = pipeline(q, gate=False)
        full_res.append((hits, ms_f))

    rows = []
    for q, (h_g, ms_g, skipped, conf), (h_f, ms_f) in zip(qs, gated_res, full_res):
        rows.append({
            "id": q["id"], "gated_ms": ms_g, "full_ms": ms_f,
            "skipped": skipped, "conf": round(conf, 3),
            "r_gated": rank(q, h_g), "r_full": rank(q, h_f),
        })

    n = len(rows)
    skip_rate = 100 * sum(1 for r in rows if r["skipped"]) / n
    def pct(key, k):
        return 100 * sum(1 for r in rows if 1 <= r[key] <= k) / n
    def ms(key, fn=statistics.mean):
        return fn([r[key] for r in rows])

    print(f"n={n}  跳过率 {skip_rate:.1f}%  阈值 T={T}")
    print(f"{'配置':<12}{'R@1':>8}{'R@5':>8}{'均值ms':>9}{'中位ms':>9}{'p90 ms':>9}")
    for name, rk, key in (("开启跳过", "r_gated", "gated_ms"), ("不开跳过", "r_full", "full_ms")):
        vals = sorted(r[key] for r in rows)
        p90 = vals[int(len(vals) * 0.9)]
        print(f"{name:<12}{pct(rk,1):>7.1f}%{pct(rk,5):>7.1f}%{ms(key):>9.0f}{ms(key, statistics.median):>9.0f}{p90:>9.0f}")
    skipped_ms = [r["gated_ms"] for r in rows if r["skipped"]]
    if skipped_ms:
        print(f"被跳过的 {len(skipped_ms)} 题：均值 {statistics.mean(skipped_ms):.0f} ms（无精排）")

    # 跳过的那些题里，跳过是否真的没损失
    sk = [r for r in rows if r["skipped"]]
    if sk:
        same = sum(1 for r in sk if r["r_gated"] == r["r_full"])
        print(f"被跳过的 {len(sk)} 题中，跳过与不跳过结果一致（名次相同）{same} 题")


if __name__ == "__main__":
    main()
