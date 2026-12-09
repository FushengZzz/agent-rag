"""诊断：找出"向量排第 1、rerank 反而排下去"的题（rerank 负收益案例）。

用途：条件 rerank 的扫描表显示 T=0.70 的 R@1 高于全量精排，
说明 rerank 在少数高置信查询上是负收益。这个脚本把那些题挑出来看细节。

⚠️ 结论强度要自觉：这类 flip 通常只有 1–3 例，
**单看案例只能提假设，不能证因果**。要验证"是不是 300 字符截断导致的"，
必须做对照实验（改 MAX_DOC_CHARS 再跑一次全量 rerank，看 R@1 变化）。

跑法：
    .venv/Scripts/python.exe -m eval.diagnose_rerank --index data/index_v2.npz --threshold 0.70
"""

import argparse
import re
from pathlib import Path

from app.retrieve import load_index, search
from eval.run_eval import load_questions

TOPK = 5


def rank_of(gold_chunk_id: str, results) -> int | None:
    for i, (c, _) in enumerate(results, 1):
        if c["chunk_id"] == gold_chunk_id:
            return i
    return None


def first_keyword_pos(question: str, text: str) -> int | None:
    """用一个粗糙代理判断"证据在哪"：取问题里的实词，看它在 chunk 里首次出现的位置。

    只是启发式——真正的证据位置需要人眼看。
    """
    words = [w for w in re.findall(r"[\u4e00-\u9fa5]{2,}", question) if len(w) >= 2]
    positions = [text.find(w) for w in words if text.find(w) >= 0]
    return min(positions) if positions else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/index_v2.npz")
    ap.add_argument("--threshold", type=float, default=0.70)
    args = ap.parse_args()

    vectors, chunks = load_index(Path(args.index))
    qs = [q for q in load_questions() if q.get("group") == "synth" and not q.get("excluded")]

    flips = []
    for q in qs:
        vec = search(q["question"], vectors, chunks, TOPK, use_cache=False, use_rerank=False)
        if not vec:
            continue
        top1_score = vec[0][1]
        # 只看"向量已经很自信"的查询
        if top1_score < args.threshold:
            continue

        reranked = search(q["question"], vectors, chunks, TOPK, use_cache=False, use_rerank=True)
        r_vec = rank_of(q["gold_chunk_id"], vec)
        r_rr = rank_of(q["gold_chunk_id"], reranked)

        # 负收益：向量排第 1，rerank 弄到第 1 名之外（或直接丢了）
        if r_vec == 1 and r_rr != 1:
            gold = next((c for c in chunks if c["chunk_id"] == q["gold_chunk_id"]), None)
            pos = first_keyword_pos(q["question"], gold["text"]) if gold else None
            flips.append({
                "id": q["id"],
                "question": q["question"],
                "top1_score": round(top1_score, 4),
                "vec_rank": r_vec,
                "rerank_rank": r_rr,
                "evidence_pos": pos,
                "gold_len": len(gold["text"]) if gold else 0,
                "in_first_300": (pos is not None and pos < 300),
                "rerank_top1": reranked[0][0]["chunk_id"] if reranked else None,
            })

    print(f"高置信(>={args.threshold})查询中被 rerank 排下去的：{len(flips)} 例\n")
    for f in flips:
        print(f"{f['id']} top1={f['top1_score']} 向量#{f['vec_rank']} → rerank#{f['rerank_rank']}")
        print(f"   Q: {f['question']}")
        print(f"   gold 长度 {f['gold_len']}，关键词首现位置 {f['evidence_pos']}，在前300字内={f['in_first_300']}")
        print(f"   rerank 的 top1 变成了 {f['rerank_top1']}")
        print()

    if flips:
        n_tail = sum(1 for f in flips if not f["in_first_300"])
        print(f"其中关键词不在前 300 字的：{n_tail}/{len(flips)} —— 这是「截断导致误判」的必要条件，不是充分条件。")


if __name__ == "__main__":
    main()
