"""把 L2 的失败拆成"没检索到"与"检索到但没答对"。

对每道题用**单次臂的确定性检索**（原 query，向量+先验 / BM25 / RRF）复现候选：
  - gold 在融合 top-5  → 证据进了上下文，答错属生成/取舍问题
  - 只在 top-6..20     → 排序/精排损失（当前精排只重排 top-5，救不回来）
  - 不在 top-20        → 召回问题（embedding/BM25 都没捞到），这是真实上限

同时统计三臂失败行里 gold 文档是否出现在 sources（doc 级 grounded）。

跑法：
    AGENT_INDEX=data/index_v6.npz AGENT_RETRIEVAL=rrf AGENT_PRIOR=0.08 \
    .venv/Scripts/python.exe -m eval.diagnose_ceiling
"""
from __future__ import annotations

import json
from pathlib import Path

from app import bm25
from app.filters import search_with_prior
from app.hybrid import rrf_merge
from app.retrieve import load_index
from eval.golds import load_gold_texts, norm

INDEX = Path("data/index_v6.npz")
QSET = Path("eval/questions_l2_hard47.jsonl")


def gold_rank(hits: list[tuple[dict, float]], gold_id: str, gold_texts: dict[str, str]) -> int | None:
    """gold 在列表里的名次（1-based）；id 命中或正文相同都算（兼容去重）。"""
    gt = gold_texts.get(gold_id)
    for i, (c, _) in enumerate(hits, 1):
        if c["chunk_id"] == gold_id or (gt and norm(c["text"]) == gt):
            return i
    return None


def main() -> None:
    qs = [json.loads(l) for l in QSET.read_text(encoding="utf-8").splitlines() if l.strip()]
    gold_texts = load_gold_texts("data/chunks_v6.jsonl")
    vectors, chunks = load_index(INDEX)
    rows = []
    for q in qs:
        vec20 = search_with_prior(q["question"], vectors, chunks, 20, alpha=0.08, index_path=INDEX)
        bm20 = bm25.search(q["question"], 20, INDEX)
        fused20 = rrf_merge([vec20, bm20], top_k=20)
        rows.append({
            "id": q["id"], "type": q["source_type"],
            "vec": gold_rank(vec20, q["gold_chunk_id"], gold_texts),
            "bm25": gold_rank(bm20, q["gold_chunk_id"], gold_texts),
            "fused": gold_rank(fused20, q["gold_chunk_id"], gold_texts),
            "gold_doc": q["expected_source"],
        })

    def bucket(r: int | None) -> str:
        if r is None:
            return ">20"
        if r <= 5:
            return "<=5"
        return "6-20"

    from collections import Counter
    print("== gold 块的名次分布（原 query，47 题）==")
    for path in ("vec", "bm25", "fused"):
        c = Counter(bucket(r[path]) for r in rows)
        print(f"  {path:5} top5 {c['<=5']:2}  6-20 {c['6-20']:2}  >20 {c['>20']:2}  "
              f"（R@5 {c['<=5']/47:.1%}，R@20 {(47-c['>20'])/47:.1%}）")

    # 单次臂的失败：按 gold 名次分类
    single = {(r["id"], r["rep"]): r for r in json.loads(Path("eval/l2_single47.json").read_text(encoding="utf-8"))}
    byid = {r["id"]: r for r in rows}
    print("\n== 单次臂失败行（68/94 对）的原因分类 ==")
    cnt = Counter()
    miss_ids = set()
    for (qid, rep), s in single.items():
        if s["answer_ok"]:
            continue
        b = bucket(byid[qid]["fused"])
        cnt[b] += 1
        if b != "<=5":
            miss_ids.add(qid)
    for b in ("<=5", "6-20", ">20"):
        print(f"  gold 在融合 {b:5}: {cnt[b]:2} 行")
    print("  检索端未进 top5 的题:", sorted(miss_ids))

    # 三臂失败行：gold 文档是否出现过（doc 级）
    print("\n== 三臂失败行中 gold 文档从未进 sources 的比例（doc 级下限）==")
    for name in ("single", "agent", "retry"):
        p = Path(f"eval/l2_{name}47.json")
        if name == "single":
            rs = json.loads(p.read_text(encoding="utf-8"))
            fails = [r for r in rs if not r["answer_ok"]]
            nog = [r for r in fails if not r["grounded"]]
        else:
            rs = json.loads(p.read_text(encoding="utf-8"))
            fails = [r for r in rs if not r["answer_ok"]]
            nog = [r for r in fails if not r["grounded"]]
        print(f"  {name:6} 失败 {len(fails):2} 行，其中 gold 文档未出现 {len(nog):2} 行 "
              f"({len(nog)/max(len(fails),1):.0%})  {sorted({r['id'] for r in nog})}")

    out = Path("eval/ceiling47.json")
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n写出 {out}")


if __name__ == "__main__":
    main()
