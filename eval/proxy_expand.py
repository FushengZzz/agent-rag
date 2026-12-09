"""Proxy 评测：只问"扩展后的 context 里有没有 gold"，不调 LLM。

秒级、可复现，用来在跑 L2 之前判断 small-to-big 值不值得上。

    .venv/Scripts/python.exe -m eval.proxy_expand --index data/index_v5.npz

判定三层（越往下越宽松，三个都报，不能只挑好看的）：
  chunk    gold_chunk_id 出现在扩展后的块集合里
  snippet  gold_snippet 前 60 字（归一化后）出现在拼好的 context 文本里
  doc      扩展后的块里至少一块来自 expected_source
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.context import build_doc_index, expand, format_for_model
from app.retrieve import load_index, search


def norm(s: str) -> str:
    """去加粗、去全部空白：跨行/加粗的 snippet 也能匹配。"""
    return re.sub(r"\s+", "", (s or "").replace("**", ""))


def load_questions(path: Path) -> list[dict]:
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    return [q for q in rows if not q.get("excluded")]


def run(qs: list[dict], vecs, chunks, doc_index, mode: str, k: int, window: int, max_chars: int) -> list[dict]:
    rows = []
    for q in qs:
        hits = search(q["question"], vecs, chunks, k, use_cache=False)
        out = expand(hits, doc_index, mode=mode, window=window, max_chars=max_chars)
        text, _ = format_for_model(out)
        got_ids = {c["chunk_id"] for c, _ in out}
        golds = q.get("gold_chunk_ids") or [q["gold_chunk_id"]]

        snippet = norm(q.get("gold_snippet"))[:60]
        rows.append({
            "id": q["id"],
            "chunk": any(g in got_ids for g in golds),
            "snippet": (snippet in norm(text)) if snippet else any(g in got_ids for g in golds),
            "doc": any(c["source"] == q["expected_source"] for c, _ in out),
            "blocks": len(out),
            "chars": sum(len(c["text"]) for c, _ in out),
        })
    return rows


def pct(rows: list[dict], key: str) -> str:
    n = sum(1 for r in rows if r[key])
    return f"{n}/{len(rows)} ({100 * n / max(len(rows), 1):.1f}%)"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/index_v5.npz")
    ap.add_argument("--questions", default="eval/questions_synth4.jsonl")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--window", type=int, default=1)
    ap.add_argument("--max-chars", type=int, default=2000)
    args = ap.parse_args()

    qs = load_questions(Path(args.questions))
    p = Path(args.index)
    vecs, chunks = load_index(p)
    doc_index = build_doc_index(chunks)
    print(f"题库 {len(qs)} 题（已剔除 excluded）；索引 {args.index} = {vecs.shape[0]} 块；k={args.k} window={args.window} max_chars={args.max_chars}\n")

    results = {}
    for mode in ("none", "neighbor", "auto", "full"):
        results[mode] = run(qs, vecs, chunks, doc_index, mode, args.k, args.window, args.max_chars)

    print("| mode | chunk 命中 | snippet 命中 | doc 命中 | 平均块数 | 平均字符 |")
    print("|---|---|---|---|---|---|")
    for mode, rows in results.items():
        avg_b = sum(r["blocks"] for r in rows) / len(rows)
        avg_c = sum(r["chars"] for r in rows) / len(rows)
        print(f"| {mode} | {pct(rows, 'chunk')} | {pct(rows, 'snippet')} | {pct(rows, 'doc')} | {avg_b:.1f} | {avg_c:.0f} |")

    # 关键子集：none 模式下 chunk 就漏掉的题，扩展能不能救回来
    miss_ids = {r["id"] for r in results["none"] if not r["chunk"]}
    print(f"\n### none 模式下 chunk 未命中的 {len(miss_ids)} 题——扩展的救援率")
    for mode in ("neighbor", "full"):
        rows = [r for r in results[mode] if r["id"] in miss_ids]
        print(f"- {mode:<9} chunk 救回 {pct(rows, 'chunk')}；snippet 命中 {pct(rows, 'snippet')}；doc 命中 {pct(rows, 'doc')}")

    # 反例：扩展有没有把原本对的题弄坏（不该有，chunk 判定只会增加）
    broke = [r["id"] for r in results["neighbor"] if r["id"] not in miss_ids and not r["chunk"]]
    print(f"\nneighbor 把原本命中的题弄坏：{broke or '无'}")

    detail = [r for r in results["neighbor"] if r["id"] in miss_ids and not r["chunk"]]
    if detail:
        print("\n仍救不回的题目：")
        for r in sorted(detail, key=lambda x: x["id"]):
            print(f"  {r['id']}  块 {r['blocks']}  字符 {r['chars']}")


if __name__ == "__main__":
    main()
