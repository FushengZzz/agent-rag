"""条件 rerank 阈值扫描。

思路：向量 top-1 分数足够高时，rerank 改不动结果（大概率是对的），直接跳过精排。
问题是阈值取多少——不拍脑袋，扫一遍看帕累托前沿。

**关键实现技巧**：每题只精排一次，缓存下来，再对多个阈值分别"决定用不用"。
否则 5 个阈值 × 72 题 × 1.2s ≈ 36 分钟，跑不动。
把"计算"和"决策"分开，是这个脚本存在的核心。

跑法：
    .venv/Scripts/python.exe -m eval.scan_threshold --index data/index_v2.npz
"""

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np

from app.retrieve import load_index, search
from eval.run_eval import load_questions

THRESHOLDS = [0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.90, 1.01]  # 1.01 = 永不跳过（等价全量 rerank）
RECALL_N = 20
TOPK = 5


def rank_of(gold_chunk_id: str, results: list[tuple[dict, float]], gold_text: str | None = None) -> int | None:
    """返回 gold 在结果里的名次（1-based），不在则 None。

    去重后部分 gold 的 chunk_id 会消失（正文仍在），所以再按正文比一次。
    """
    for i, (c, _) in enumerate(results, 1):
        if c["chunk_id"] == gold_chunk_id:
            return i
        if gold_text and "".join(c["text"].split()) == gold_text:
            return i
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/index_v2.npz")
    args = ap.parse_args()

    idx_path = Path(args.index)
    vectors, chunks = load_index(idx_path)
    gold_texts = {}
    ref = Path("data/chunks_v5.jsonl")
    if ref.exists():
        for line in ref.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                gold_texts[r["chunk_id"]] = "".join(r["text"].split())
    qs = [q for q in load_questions() if q.get("group") == "synth" and not q.get("excluded")]
    print(f"题数 {len(qs)}，阈值网格 {THRESHOLDS[:-1]}")

    # 每个阈值累计：命中数、跳过数
    hits = {t: 0 for t in THRESHOLDS}
    skips = {t: 0 for t in THRESHOLDS}
    latency_total = 0.0

    for q in qs:
        t0 = time.perf_counter()
        # 一次向量召回（拿 top-1 分数 + top-n 候选）
        vec_results = search(q["question"], vectors, chunks, RECALL_N, use_cache=False,
                             index_path=idx_path, use_rerank=False)
        top1_score = vec_results[0][1] if vec_results else 0.0

        # 一次精排（只算这一次，供所有阈值复用）
        rr_start = time.perf_counter()
        reranked = search(q["question"], vectors, chunks, TOPK, use_cache=False,
                          index_path=idx_path, use_rerank=True)
        latency_total += time.perf_counter() - rr_start

        # 对每个阈值分别决策
        for T in THRESHOLDS:
            use = reranked if top1_score < T else vec_results[:TOPK]
            if top1_score >= T:
                skips[T] += 1
            r = rank_of(q["gold_chunk_id"], use, gold_texts.get(q["gold_chunk_id"]))
            if r == 1:
                hits[T] += 1

    n = len(qs)
    full_rerank_latency = latency_total / n      # 全量精排的单题平均耗时（秒）
    base_latency = 0.0092                        # 向量检索中位耗时，实测值

    print(f"\n{'阈值':>6} {'跳过率':>8} {'R@1':>8} {'估算均延迟':>12}")
    for T in THRESHOLDS:
        skip_rate = skips[T] / n
        # 跳过的不精排（只花向量耗时），没跳过的付全量精排耗时
        est = (1 - skip_rate) * full_rerank_latency + base_latency
        label = "永不跳过" if T > 1 else f"{T:.2f}"
        print(f"{label:>6} {skip_rate:>7.1%} {hits[T]/n:>7.2%} {est*1000:>10.0f}ms")


if __name__ == "__main__":
    main()
