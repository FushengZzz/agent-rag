"""E3：dev/test 切分，参数只在 dev 上选，test 上报数。

为什么必须做：
  T=0.75 与 α=0.08 都是在全部 72 题上扫出来的，再用同一批题报分 → 乐观偏差。
  这里把 72 题按固定 seed 切成 dev 48 / test 24：只在 dev 上选 α 与 T，
  test 只用于最终报数（不参与任何选择）。

跑法：
    .venv/Scripts/python.exe -m eval.devtest
"""
from __future__ import annotations

import json
import random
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
ALPHAS = [0.0, 0.03, 0.05, 0.08, 0.10, 0.15]
THRESHOLDS = [0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.90, 1.01]
SEED = 42


def main() -> None:
    vecs, chunks = load_index(P)
    bm25.build(P)
    mask = np.array([c.get("source_type") in BOOST_TYPES for c in chunks])
    from eval.golds import load_gold_texts
    ref = load_gold_texts("data/chunks_v5.jsonl")   # 归一化，配合"去重后按正文匹配"
    qs = [json.loads(l) for l in Path("eval/questions_synth4.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    qs = [q for q in qs if not q.get("excluded")]
    random.Random(SEED).shuffle(qs)
    dev, test = qs[:48], qs[48:]
    print(f"dev {len(dev)} / test {len(test)}（seed={SEED}）")

    def rank(q, hits):
        golds = set(q.get("gold_chunk_ids") or [q["gold_chunk_id"]])
        gt = {ref[g] for g in golds if g in ref}
        for i, (c, _) in enumerate(hits, 1):
            if c["chunk_id"] in golds or "".join(c["text"].split()) in gt:
                return i
        return 0

    # 预计算：每题向量分与 BM25 结果（与参数无关）
    pre = {}
    for q in qs:
        qv = encode_query(q["question"])
        pre[q["id"]] = (qv, vecs @ qv, bm25.search(q["question"], 50, P))

    def rrf_hits(q, alpha):
        _, s, b = pre[q["id"]]
        s2 = s + alpha * mask
        v = [(chunks[i], float(s2[i])) for i in np.argsort(-s2)[:50]]
        return rrf_merge([v, b], top_k=20)

    # --- 在 dev 上选 alpha（不涉及精排）---
    best_alpha, best_acc = 0.0, -1
    for a in ALPHAS:
        acc = sum(1 for q in dev if rank(q, rrf_hits(q, a)) == 1)
        print(f"  dev alpha={a:<5} R@1 {acc}/{len(dev)} = {100*acc/len(dev):.1f}%")
        if acc > best_acc:
            best_alpha, best_acc = a, acc
    print(f"→ 选中 alpha={best_alpha}")

    # --- 在 dev 上选 T（每题只精排一次，供所有阈值复用）---
    dev_cache = []
    for q in dev:
        fused = rrf_hits(q, best_alpha)
        # 门控用**原始**向量余弦分：先验是偏置不是置信度，加进去会把分数整体抬高、
        # 让更多查询被误判为"自信"而跳过精排（实测 T=0.75 时掉 6pp）
        _, s, _ = pre[q["id"]]
        conf = float(s.max())
        dev_cache.append((q, fused, conf, rerank(q["question"], fused, top_k=5)))
    best_T, best_T_acc = 1.01, -1
    for T in THRESHOLDS:
        acc, skips = 0, 0
        for q, fused, top1, rr in dev_cache:
            if top1 >= T:
                skips += 1
                hits = fused[:5]
            else:
                hits = rr
            acc += rank(q, hits) == 1
        print(f"  dev T={T:<5} R@1 {acc}/{len(dev)} = {100*acc/len(dev):.1f}%  跳过 {skips}/{len(dev)}")
        # 同精度时取**更小**的 T（跳过更多、延迟更低）
        if acc > best_T_acc or (acc == best_T_acc and T < best_T):
            best_T, best_T_acc = T, acc
    print(f"→ 选中 T={best_T}")

    # --- test 上只报数，不再选参 ---
    base_ok, full_ok, full_ranks = [], [], []
    for q in test:
        v = search(q["question"], vecs, chunks, 20, use_cache=False, index_path=P)
        base_ok.append(rank(q, v) == 1)
        fused = rrf_hits(q, best_alpha)
        _, s, _ = pre[q["id"]]
        conf = float(s.max())
        hits = fused[:5] if conf >= best_T else rerank(q["question"], fused, top_k=5)
        r = rank(q, hits)
        full_ok.append(r == 1)
        full_ranks.append(r)

    n = len(test)
    kb, kf = sum(base_ok), sum(full_ok)
    lb, hb = wilson_ci(kb, n)
    lf, hf = wilson_ci(kf, n)
    n01, n10, p = mcnemar_exact(base_ok, full_ok)
    print(f"\n=== test（n={n}，未参与选参）===")
    print(f"基线（纯向量）: {kb}/{n} = {100*kb/n:.1f}%  R@1  (95%CI {100*lb:.1f}–{100*hb:.1f})")
    print(f"全栈(α={best_alpha}, T={best_T}): {kf}/{n} = {100*kf/n:.1f}%  R@1  (95%CI {100*lf:.1f}–{100*hf:.1f})")
    print(f"配对翻转 +{n01}/−{n10}，McNemar p={p:.4f}")
    print(f"全栈 R@5: {100*sum(1 for r in full_ranks if 1<=r<=5)/n:.1f}%")


if __name__ == "__main__":
    main()
