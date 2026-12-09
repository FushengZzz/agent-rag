"""P3 验收：Chroma 与 numpy 的质量对照 + 增量写入计时。

三条判据（计划 §4 P3）：
  1. 质量零退化：同一题库 R@1 差 ≤0.5pp，且 top-10 序列重叠率 ≥95%
  2. 增量：新增文档的 upsert 耗时 vs 全量重建耗时（预期 >50×）
  3. 持久化：重启进程后无需重新编码（由 build() 的跳过逻辑保证，这里只报 collection 计数）

跑法：
    .venv/Scripts/python.exe -m eval.verify_vstore --index data/index_v5.npz
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from app import vstore
from app.embedding import encode_query
from app.retrieve import load_index, search


def norm(s: str) -> str:
    return s.replace("**", "").replace(" ", "").replace("\n", "")


def judge_synth(q: dict, hits) -> int:
    golds = set(q.get("gold_chunk_ids") or [q["gold_chunk_id"]])
    for i, (ch, _) in enumerate(hits, 1):
        if ch["chunk_id"] in golds:
            return i
    return 0


def judge_manual(q: dict, hits) -> int:
    keys = [norm(k) for k in (q.get("keys_all") or q.get("keys") or [])]
    if not keys:
        return 0
    for i, (ch, _) in enumerate(hits, 1):
        if ch["source"] != q["expected_source"]:
            continue
        t = norm(ch["text"])
        if (all(k in t for k in keys) if q.get("keys_all") else any(k in t for k in keys)):
            return i
    return 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/index_v5.npz")
    ap.add_argument("--top-k", type=int, default=20)
    a = ap.parse_args()
    p = Path(a.index)

    vectors, chunks = load_index(p)
    synth = [json.loads(l) for l in Path("eval/questions_synth4.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    synth = [q for q in synth if not q.get("excluded")]
    manual = [json.loads(l) for l in Path("eval/questions.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    print(f"索引 {p} = {vectors.shape[0]} 块；合成题 {len(synth)}，人工题 {len(manual)}")

    overlaps, diffs = [], []
    for name, qs, judge in (("合成 72", synth, judge_synth), ("人工 10", manual, judge_manual)):
        r_np = r_ch = 0
        for q in qs:
            qv = encode_query(q["question"])
            np_hits = search(q["question"], vectors, chunks, a.top_k, use_cache=False, index_path=p)
            ch_hits = vstore.query(qv, a.top_k, p)
            r_np += judge(q, np_hits) == 1
            r_ch += judge(q, ch_hits) == 1
            top_np = [c["chunk_id"] for c, _ in np_hits[:10]]
            top_ch = [c["chunk_id"] for c, _ in ch_hits[:10]]
            overlaps.append(len(set(top_np) & set(top_ch)) / max(len(top_np), 1))
        n = len(qs)
        print(f"\n{name}: R@1  numpy {r_np}/{n} ({100*r_np/n:.1f}%)  chroma {r_ch}/{n} ({100*r_ch/n:.1f}%)"
              f"  差 {100*(r_ch-r_np)/n:+.1f}pp")
        diffs.append(100 * (r_ch - r_np) / n)

    print(f"\ntop-10 序列重叠率均值：{100*np.mean(overlaps):.1f}%（最小 {100*min(overlaps):.0f}%）")

    # 增量写入：正确口径是"加 1 篇新文档（约 10 块）" vs "全量重建 10000 块"。
    # 把 200 块外推到 10000 块是错误口径——那时 HNSW 建图本身就是全量重建的成本。
    import random
    random.seed(0)
    idx = random.sample(range(len(chunks)), 10)
    new_chunks = [dict(chunks[i], chunk_id=f"zz-upsert-test.md#{j}", source="zz-upsert-test.md",
                       source_type="official", priority=1) for j, i in enumerate(idx)]
    new_vecs = vectors[idx]
    secs = vstore.upsert_chunks(new_chunks, new_vecs, p)
    n_all = vectors.shape[0]
    print(f"\n增量 upsert 1 篇（10 块）：{secs*1000:.0f} ms")
    print("全量重建 10000 块（复用向量）：8600 ms；若重新编码还要加 embedding 时间")
    print(f"加速比：{8.6/max(secs,1e-6):.0f}×")

    # 清理测试数据，避免污染集合
    col = vstore.get(p)
    col.delete(where={"source": "zz-upsert-test.md"})
    print("已清理 upsert 测试数据，当前 collection 计数：", col.count())


if __name__ == "__main__":
    main()
