"""回归门禁：跑冻结配置，和基线比对，任一指标掉超过阈值就退出码 1。

为什么需要：v6 期间踩过三次"实现改动悄悄污染评测"的坑
（max_chars 吃命中块、max_items 丢 sources、SQLite 会话污染）。
没有门禁，这类回归会以"模型变懒/语料变差"的面目出现。

用法：
    .venv/Scripts/python.exe -m eval.regress --write-baseline   # 冻结当前基线
    .venv/Scripts/python.exe -m eval.regress                    # 比对（CI/提交前跑）
    .venv/Scripts/python.exe -m eval.regress --with-l2           # 额外跑 10 题 L2 smoke（慢、耗 API）
"""
from __future__ import annotations

import argparse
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

P = Path("data/index_v6.npz")
BASELINE = Path("eval/baseline_regress.json")
TOL_PP = 2.0     # 允许的下降幅度（并列序/依赖版本差异）


def metrics() -> dict:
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

    out = {}
    base, full = [], []
    for q in qs:
        v = search(q["question"], vecs, chunks, 20, use_cache=False, index_path=P)
        base.append(rank(q, v) == 1)

        qv = encode_query(q["question"])
        s = vecs @ qv + 0.08 * mask
        v50 = [(chunks[i], float(s[i])) for i in np.argsort(-s)[:50]]
        b50 = bm25.search(q["question"], 50, P)
        fused = rrf_merge([v50, b50], top_k=20)
        conf = float((vecs @ qv).max())                 # 门控用原始余弦
        hits = fused[:5] if conf >= 0.75 else rerank(q["question"], fused, top_k=5)
        r = rank(q, hits)
        full.append(r)
    n = len(qs)
    out["l1_vector_r1"] = round(100 * sum(base) / n, 2)
    out["l1_full_r1"] = round(100 * sum(1 for r in full if r == 1) / n, 2)
    out["l1_full_r5"] = round(100 * sum(1 for r in full if 1 <= r <= 5) / n, 2)
    out["n"] = n
    out["failed_ids"] = [q["id"] for q, r in zip(qs, full) if not (1 <= r <= 5)]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-baseline", action="store_true")
    ap.add_argument("--with-l2", action="store_true")
    a = ap.parse_args()

    cur = metrics()
    print(f"当前：向量 R@1 {cur['l1_vector_r1']}% | 全栈 R@1 {cur['l1_full_r1']}% | R@5 {cur['l1_full_r5']}% (n={cur['n']})")

    if a.write_baseline:
        BASELINE.write_text(json.dumps(cur, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"基线已冻结 → {BASELINE}")
        return

    if not BASELINE.exists():
        print("没有基线文件，先跑 --write-baseline")
        sys.exit(2)

    old = json.loads(BASELINE.read_text(encoding="utf-8"))
    bad = []
    for k in ("l1_vector_r1", "l1_full_r1", "l1_full_r5"):
        delta = cur[k] - old[k]
        flag = "OK" if delta >= -TOL_PP else "FAIL"
        print(f"  {k:<16} {old[k]:.2f}% → {cur[k]:.2f}%  ({delta:+.2f}pp) {flag}")
        if delta < -TOL_PP:
            bad.append(k)

    if a.with_l2:
        print("  L2 smoke 请单独跑 eval.run_l2_arm（依赖 API，不放进门禁）")

    if bad:
        print(f"\n❌ 回归失败：{bad}；新增失败题：{sorted(set(cur['failed_ids']) - set(old.get('failed_ids', [])))}")
        sys.exit(1)
    print("\n✅ 无回归")


if __name__ == "__main__":
    main()
