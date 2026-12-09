"""P4 反证：在 gold 落在 tutorial/note 的分层题上，filter 会不会把该答的问题也过滤掉。

配置：
  full           全库 9464
  mid            official + self + textbook（P4 主实验用的）
  official_only  official + self
  non_official   tutorial + note（对照组：证明这些题的答案确实只在这两类里）

跑法：
    .venv/Scripts/python.exe -m eval.exp_filter_strat
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from app import bm25
from app.hybrid import rrf_merge
from app.retrieve import load_index, search

CONFIGS = {
    "full": None,
    "mid": {"official", "self", "textbook"},
    "official_only": {"official", "self"},
    "non_official": {"tutorial", "note"},
}


def main() -> None:
    p = Path("data/index_v6.npz")
    vecs, chunks = load_index(p)
    bm25.build(p)
    stypes = np.array([c.get("source_type", "unknown") for c in chunks])

    qs = [json.loads(l) for l in Path("eval/questions_strat.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    ref = {}
    for line in Path("data/chunks_v5.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            ref[r["chunk_id"]] = "".join(r["text"].split())

    def judge(q, hits):
        g = q["gold_chunk_id"]
        gt = ref.get(g, "")
        for i, (c, _) in enumerate(hits, 1):
            if c["chunk_id"] == g or (gt and "".join(c["text"].split()) == gt):
                return i
        return 0

    print(f"分层题 {len(qs)} 道（tutorial/note 各 10）；索引 {len(chunks)} 块\n")
    print("| 配置 | 候选块 | 向量 R@1 | RRF R@1 | RRF R@5 |")
    print("|---|---|---|---|---|")
    for name, allow in CONFIGS.items():
        keep = np.ones(len(chunks), bool) if allow is None else np.isin(stypes, list(allow))
        idx = np.where(keep)[0]
        sub_v, sub_c = vecs[idx], [chunks[i] for i in idx]
        sub_ids = {c["chunk_id"] for c in sub_c}
        r_vec, r_rrf = [], []
        for q in qs:
            v = search(q["question"], sub_v, sub_c, 20, use_cache=False, path=None) if False else \
                search(q["question"], sub_v, sub_c, 20, use_cache=False)
            b = [(c, s) for c, s in bm25.search(q["question"], 50, p) if c["chunk_id"] in sub_ids]
            fused = rrf_merge([v, b], top_k=20)
            r_vec.append(judge(q, v))
            r_rrf.append(judge(q, fused))
        n = len(qs)
        r1 = lambda xs: f"{100*sum(1 for x in xs if x==1)/n:.1f}%"
        r5 = f"{100*sum(1 for x in r_rrf if 1<=x<=5)/n:.1f}%"
        print(f"| {name} | {len(idx)} | {r1(r_vec)} | {r1(r_rrf)} | {r5} |")


if __name__ == "__main__":
    main()
