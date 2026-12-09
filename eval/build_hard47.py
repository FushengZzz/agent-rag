"""构建 47 题难题集（questions_l2_hard47.jsonl）。

两件事：
1. 去掉旧 20 题里与 questions_l2_new.jsonl 重复的 3 题（M042/M043/M051）；
2. 从 questions_more 里再取 30 题（keys 逐条在 gold 正文里校验过），
   让"单次 / Agent / 条件重试"三臂对比的 n 从 40 行提到 94 行。

跑法：.venv/Scripts/python.exe -m eval.build_hard47
"""
from __future__ import annotations

import json
from pathlib import Path

from eval.gen_more import desc_overlap
from eval.golds import load_gold_texts, norm

NEW = [
    # (原 id, keys)  official
    ("M002", ["Item not found"]),
    ("M010", ["latest_reminder"]),
    ("M022", ["$Env:ADMIN_EMAIL"]),
    ("M027", ["image/png"]),
    ("M030", ["Responses API"]),
    ("M034", ["one of the fastest"]),
    ("M035", ["201"]),
    ("M038", ["logprobs+1"]),
    ("M040", ["deepseek_web_search"]),
    # textbook
    ("M044", ["d2l import torch"]),
    ("M045", ["EncoderDecoder"]),
    ("M048", ["argmax"]),
    ("M052", ["tf.Variable"]),
    ("M070", ["id(Z)"]),
    # tutorial
    ("M078", ["deepspeed --num_gpus"]),
    ("M079", ["lora_config_dict"]),
    ("M081", ["ffn_dim"]),
    ("M085", ["lora_alpha=32"]),
    ("M089", ["served-model-name"]),
    ("M091", ["uvicorn==0.24.0.post1"]),
    ("M092", ["2500"]),
    ("M094", ["AIME2025"]),
    # note
    ("M099", ["auto_id=True"]),
    ("M102", ["text-embedding-3-large"]),
    ("M105", ["cut_for_search"]),
    ("M107", ["decoder-only"]),
    ("M111", ["780 GB"]),
    ("M112", ["基于窗口"]),
    ("M114", ["langchain-chroma"]),
    ("M119", ["F.softmax"]),
]
DUP_WITH_NEW = {"H09", "H10", "H12"}  # M042/M043/M051 与 questions_l2_new 重复


def main() -> None:
    gt = load_gold_texts("data/chunks_v6.jsonl")
    chunks = {}
    for line in Path("data/chunks_v6.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            chunks[r["chunk_id"]] = r
    more = {r["id"]: r for r in
            (json.loads(l) for l in Path("eval/questions_more.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())}

    keep = [json.loads(l) for l in
            Path("eval/questions_l2_hard.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    keep = [q for q in keep if q["id"] not in DUP_WITH_NEW]

    out = []
    for i, q in enumerate(keep, 1):
        q = dict(q)
        q["id"] = f"H{i:02d}"
        out.append(q)

    for src_id, keys in NEW:
        m = more[src_id]
        text = gt.get(m["gold_chunk_id"])
        assert text, f"{src_id} gold chunk 不在 v6"
        miss = [k for k in keys if norm(k) not in text]
        assert not miss, f"{src_id} keys {miss} 不在 gold 正文里"
        i = len(out) + 1
        out.append({
            "id": f"H{i:02d}",
            "group": "more",
            "question": m["question"],
            "gold_chunk_id": m["gold_chunk_id"],
            "gold_snippet": chunks[m["gold_chunk_id"]]["text"][:60],
            "expected_source": m["expected_source"],
            "source_type": m["source_type"],
            "desc_overlap": round(desc_overlap(m["question"], chunks[m["gold_chunk_id"]]["text"]), 2),
            "excluded": None,
            "keys": keys,
            "note": f"难题集（原 {src_id}）",
        })

    ids = [q["id"] for q in out]
    assert len(ids) == len(set(ids)), "id 重复"
    Path("eval/questions_l2_hard47.jsonl").write_text(
        "\n".join(json.dumps(q, ensure_ascii=False) for q in out) + "\n", encoding="utf-8")

    from collections import Counter
    print(f"写出 {len(out)} 题 -> eval/questions_l2_hard47.jsonl")
    print("来源分布:", dict(Counter(q["source_type"] for q in out)))
    print("描述重合中位:", sorted(q["desc_overlap"] for q in out)[len(out) // 2])


if __name__ == "__main__":
    main()
