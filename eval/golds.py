"""gold 正文归一化加载（供所有评测脚本共用）。

背景：去重（v6）会让部分 gold 的 chunk_id 消失，但正文仍以"保留副本"的形式存在，
所以判定要支持"chunk_id 命中 **或** 正文相同"。

**踩过的坑**：各脚本里写成 `"".join(c["text"].split()) in {原始 text}`，
左边归一化、右边没归一化 —— 只有不含任何空白的块才可能匹配，
导致受去重影响的题（S012/S060）被永久判错。

用法：
    from eval.golds import load_gold_texts
    gt = load_gold_texts("data/chunks_v5.jsonl")   # {chunk_id: 归一化正文}
"""
from __future__ import annotations

import json
from pathlib import Path


def norm(text: str) -> str:
    return "".join((text or "").split())


def load_gold_texts(path: str | Path = "data/chunks_v5.jsonl") -> dict[str, str]:
    p = Path(path)
    out: dict[str, str] = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out[r["chunk_id"]] = norm(r["text"])
    return out


def hit_gold(chunk: dict, gold_ids: set[str], gold_texts: dict[str, str]) -> bool:
    """chunk 是否是 gold：id 命中，或正文（归一化后）与任一 gold 相同。"""
    if chunk["chunk_id"] in gold_ids:
        return True
    gt = {gold_texts[g] for g in gold_ids if g in gold_texts}
    return bool(gt) and norm(chunk["text"]) in gt
