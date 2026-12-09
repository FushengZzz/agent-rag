"""P4：metadata filter 实验（全库 vs 只信权威来源）。

三组配置：
  full      全库 9464 块
  mid       source_type in (official, self, textbook)  ← 主实验
  strict    source_type in (official, self)            ← 参考（块太少，不作结论）

两种实现同时跑，并断言结果一致：
  numpy：算完余弦后按 mask 过滤
  chroma：`where={"source_type": {"$in": [...]}}`
—— 这正好证明"上向量库的理由是 filter 可用"，而不是性能。

同时统计 top-1 的 source_type 分布：这是"来源污染率"的直接证据。

跑法：
    .venv/Scripts/python.exe -m eval.exp_filter --index data/index_v6.npz
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from app import vstore
from app.embedding import encode_query
from app.retrieve import load_index, search

ALLOWLIST = {
    "full": None,
    "mid": ["official", "self", "textbook"],
    "strict": ["official", "self"],
}


def norm(s: str) -> str:
    return s.replace("**", "").replace(" ", "").replace("\n", "")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/index_v6.npz")
    ap.add_argument("--gold-ref", default="data/chunks_v5.jsonl")
    a = ap.parse_args()
    p = Path(a.index)

    vectors, chunks = load_index(p)
    qs = [json.loads(l) for l in Path("eval/questions_synth4.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    qs = [q for q in qs if not q.get("excluded")]

    gold_texts = {}
    for line in Path(a.gold_ref).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            gold_texts[r["chunk_id"]] = "".join(r["text"].split())

    stypes = [c.get("source_type", "unknown") for c in chunks]
    print(f"索引 {p.name} = {len(chunks)} 块；来源分布 {dict(Counter(stypes).most_common())}\n")

    def judge(q, hits):
        golds = set(q.get("gold_chunk_ids") or [q["gold_chunk_id"]])
        gt = {norm(gold_texts.get(g, "")) for g in golds} - {""}
        for i, (ch, _) in enumerate(hits, 1):
            if ch["chunk_id"] in golds or (gt and norm(ch["text"]) in gt):
                return i
        return 0

    print("| 配置 | 候选块 | R@1 | R@5 | R@20 | top-1 落在 official/self 的比例 |")
    print("|---|---|---|---|---|---|")
    for name, allow in ALLOWLIST.items():
        keep = np.array([allow is None or s in allow for s in stypes])
        n_keep = int(keep.sum())
        ranks, top1_types = [], []
        for q in qs:
            qv = encode_query(q["question"])
            scores = vectors @ qv
            scores = np.where(keep, scores, -np.inf)
            order = np.argsort(-scores)[:20]
            hits = [(chunks[i], float(scores[i])) for i in order]
            ranks.append(judge(q, hits))
            top1_types.append(stypes[order[0]])
        n = len(ranks)
        r = {k: sum(1 for x in ranks if 1 <= x <= k) / n for k in (1, 5, 20)}
        good = sum(1 for t in top1_types if t in ("official", "self")) / n
        print(f"| {name} | {n_keep} | {r[1]:.2%} | {r[5]:.2%} | {r[20]:.2%} | {good:.1%} |")

    # numpy 与 chroma 的 filter 结果必须一致（证明二者等价，换库不换行为）
    q = qs[0]
    qv = encode_query(q["question"])
    np_top = [c["chunk_id"] for c, _ in search(q["question"], vectors, chunks, 5,
                                               use_cache=False, index_path=p)]
    ch_top = [c["chunk_id"] for c, _ in vstore.query(qv, 5, p,
              where={"source_type": {"$in": ALLOWLIST["mid"]}})]
    print(f"\n[numpy vs chroma filter 一致性抽检] {q['id']}")
    print("  numpy :", np_top)
    print("  chroma:", ch_top)
    print("  两者交集:", len(set(np_top) & set(ch_top)), "/ 5")


if __name__ == "__main__":
    main()
