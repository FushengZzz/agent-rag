"""为什么"精排 20 取 5"在 L1 涨、端到端降：逐题拆解。

对 47 题确定性复现两种配置（不调 LLM）：
  pool5 : 融合 top-5 → (门控未跳过时) 精排 5 取 5
  pool20: 融合 top-20 → (门控未跳过时) 精排 20 取 5
统计：
  1. gold 是否在最终 top-5：毛增益 / 毛损失（不是净额）
  2. 每题最终 5 个块里有多少个被换掉（替换幅度）
  3. 被换进来的块来自哪里（同篇/跨篇、同框架分栏/异框架分栏）
  4. 与 L2 答案翻转对齐：gold 丢了 → 答案是否真的变错

跑法：
    AGENT_INDEX=data/index_v6.npz AGENT_PRIOR=0.08 \
    .venv/Scripts/python.exe -m eval.why_pool20
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from app import bm25
from app.embedding import encode_query
from app.filters import search_with_prior
from app.hybrid import rrf_merge
from app.rerank import rerank
from app.retrieve import load_index
from eval.golds import load_gold_texts, norm

INDEX = Path("data/index_v6.npz")
QSET = Path("eval/questions_l2_hard47.jsonl")
T = 0.75


def gold_in(hits, gid, gt):
    for i, (c, _) in enumerate(hits, 1):
        if c["chunk_id"] == gid or (gt and norm(c["text"]) == gt):
            return i
    return None


def main() -> None:
    qs = [json.loads(l) for l in QSET.read_text(encoding="utf-8").splitlines() if l.strip()]
    gt = load_gold_texts("data/chunks_v6.jsonl")
    V, C = load_index(INDEX)
    old = {(r["id"], r["rep"]): r for r in json.loads(Path("eval/l2_single47.json").read_text(encoding="utf-8"))}
    new = {(r["id"], r["rep"]): r for r in json.loads(Path("eval/l2_single47_p20.json").read_text(encoding="utf-8"))}

    gains, losses, kept, changed_slots = [], [], [], []
    detail = []
    for q in qs:
        conf = float((V @ encode_query(q["question"])).max())
        v = search_with_prior(q["question"], V, C, 50, alpha=0.08, index_path=INDEX)
        b = bm25.search(q["question"], 50, INDEX)
        f5 = rrf_merge([v, b], top_k=5)
        f20 = rrf_merge([v, b], top_k=20)
        gated = conf < T
        h5 = rerank(q["question"], f5, 5) if gated else f5
        h20 = rerank(q["question"], f20, 5) if gated else f20[:5]
        r5 = gold_in(h5, q["gold_chunk_id"], gt.get(q["gold_chunk_id"]))
        r20 = gold_in(h20, q["gold_chunk_id"], gt.get(q["gold_chunk_id"]))
        ids5 = [c["chunk_id"] for c, _ in h5]
        ids20 = [c["chunk_id"] for c, _ in h20]
        slots = sum(1 for x, y in zip(ids5, ids20) if x != y)
        changed_slots.append(slots)
        if r5 and r20:
            kept.append(q["id"])
        elif r20 and not r5:
            gains.append(q["id"])
            detail.append(f"[Gain] {q['id']} gold {r5}->{r20}  新增块 {[i for i in ids20 if i not in ids5]}")
        elif r5 and not r20:
            losses.append(q["id"])
            detail.append(f"[Loss] {q['id']} gold {r5}->{r20}  被换入 {[i for i in ids20 if i not in ids5]}")

        # 与答案翻转对齐
        o = [old[(q["id"], i)]["answer_ok"] for i in (0, 1)]
        n = [new[(q["id"], i)]["answer_ok"] for i in (0, 1)]
        if sum(o) > sum(n) and q["id"] in losses:
            detail.append(f"   ↳ 答案变坏且 gold 被挤出：{sum(o)}/2 -> {sum(n)}/2")

    print(f"gold 保留 {len(kept)} 题 | 毛增益 {len(gains)} {gains} | 毛损失 {len(losses)} {losses}")
    print(f"最终 5 槽平均替换 {sum(changed_slots)/len(changed_slots):.2f} 个；"
          f"替换 >=2 个的题 {sum(1 for s in changed_slots if s >= 2)}/{len(changed_slots)}；"
          f"完全不变的题 {sum(1 for s in changed_slots if s == 0)}")
    print("\n".join(detail))

    # 答案翻转的分布：系统性（两轮都翻）还是单轮噪声
    sys_bad = sys_good = noisy = 0
    for q in qs:
        o = sum(old[(q["id"], i)]["answer_ok"] for i in (0, 1))
        n = sum(new[(q["id"], i)]["answer_ok"] for i in (0, 1))
        if n < o and o == 2:
            sys_bad += 1
        elif n > o and n == 2:
            sys_good += 1
        elif n != o:
            noisy += 1
    print(f"\n答案翻转：两轮都由对变错 {sys_bad} 题；两轮都由错变对 {sys_good} 题；单轮波动 {noisy} 题")


if __name__ == "__main__":
    main()
