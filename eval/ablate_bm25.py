"""P2 消融：向量 / BM25 / RRF 三组对比。

两组题分开统计，口径不同不能混：
  合成题 72 道 —— 有 gold_chunk_id，按**块级**判定（gold 块在 top-k 内）
  人工题 10 道 —— 只有 expected_source + keys，按**来源+关键词**判定（与 L1 一致）

指标：R@1 / R@5 / R@20（20 是这次的关键：决定 BM25 能捞回多少"文档级缺失"）

跑法：
    .venv/Scripts/python.exe -m eval.ablate_bm25 --index data/index_v5.npz
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from app import bm25
from app.hybrid import rrf_merge
from app.retrieve import load_index, search

K_LIST = (1, 5, 20)


def load_synth(path: Path) -> list[dict]:
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    return [q for q in rows if not q.get("excluded")]


def load_manual(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def norm(s: str) -> str:
    return s.replace("**", "").replace(" ", "").replace("\n", "")


def judge_synth(q: dict, hits: list[tuple[dict, float]], gold_texts: dict[str, str] | None = None) -> int:
    """返回 1-based 名次；未命中返回 0。

    去重（v6）会让部分 gold 的 chunk_id 消失但正文仍在，所以除 id 外再比一次正文：
    否则合并重复副本反而会把指标拉低，那是标注问题不是检索问题。
    """
    golds = set(q.get("gold_chunk_ids") or [q["gold_chunk_id"]])
    gt = {norm(gold_texts.get(g, "")) for g in golds} - {""}
    for i, (ch, _) in enumerate(hits, 1):
        if ch["chunk_id"] in golds or (gt and norm(ch["text"]) in gt):
            return i
    return 0


def judge_manual(q: dict, hits: list[tuple[dict, float]]) -> int:
    keys = [norm(k) for k in (q.get("keys_all") or q.get("keys") or [])]
    if not keys:
        return 0
    for i, (ch, _) in enumerate(hits, 1):
        if ch["source"] != q["expected_source"]:
            continue
        text = norm(ch["text"])
        ok = all(k in text for k in keys) if q.get("keys_all") else any(k in text for k in keys)
        if ok:
            return i
    return 0


def rates(ranks: list[int]) -> dict:
    n = len(ranks)
    return {f"R@{k}": round(sum(1 for r in ranks if 1 <= r <= k) / n, 4) for k in K_LIST}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/index_v5.npz")
    ap.add_argument("--synth", default="eval/questions_synth4.jsonl")
    ap.add_argument("--manual", default="eval/questions.jsonl")
    ap.add_argument("--recall-n", type=int, default=50)
    ap.add_argument("--gold-ref", default="data/chunks_v5.jsonl",
                    help="gold chunk_id -> 正文的参照文件（去重后 id 可能消失，正文仍在）")
    args = ap.parse_args()

    p = Path(args.index)
    vectors, chunks = load_index(p)
    gold_texts = {}
    ref = Path(args.gold_ref)
    if ref.exists():
        for line in ref.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                gold_texts[r["chunk_id"]] = "".join(r["text"].split())

    def run(config: str, q: dict) -> list[tuple[dict, float]]:
        if config == "vector":
            return search(q["question"], vectors, chunks, 20, use_cache=False, index_path=p)
        if config == "bm25":
            return bm25.search(q["question"], 20, p)
        vec = search(q["question"], vectors, chunks, args.recall_n, use_cache=False, index_path=p)
        bm = bm25.search(q["question"], args.recall_n, p)
        return rrf_merge([vec, bm], top_k=20)

    for name, qs, judge in (
        ("合成题 72（块级）", load_synth(Path(args.synth)), lambda q, h: judge_synth(q, h, gold_texts)),
        ("人工题 10（来源+关键词）", load_manual(Path(args.manual)), judge_manual),
    ):
        print(f"\n### {name}")
        print("| 配置 | " + " | ".join(f"R@{k}" for k in K_LIST) + " | MRR |")
        print("|---|" + "---|" * (len(K_LIST) + 1))
        for config in ("vector", "bm25", "rrf"):
            ranks = [judge(q, run(config, q)) for q in qs]
            r = rates(ranks)
            mrr = sum(1 / r0 for r0 in ranks if r0) / len(ranks)
            print(f"| {config} | " + " | ".join(f"{r[f'R@{k}']:.2%}" for k in K_LIST) + f" | {mrr:.4f} |")


if __name__ == "__main__":
    main()
