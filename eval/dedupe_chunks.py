"""块级去重（P1.5）：同一段文本在多篇文档里重复时，只保留最权威的一份。

为什么需要：P3 验收时发现一道题的两块余弦完全相同（0.703356），查下来是
  `deepseek-safety.md#7` 与 `deepseek-build-a-chatbot.md#5` **逐字相同**。
全量统计：310 组重复、涉及 846 块、冗余 536 块（5.4%），几乎全在 self-llm 的模板教程里。
文档级去重（P1 之前做过）抓不到"单块级"的复制。

保留规则：priority 小（更权威）优先 → 文本更长优先 → chunk_id 字典序。
向量不重新编码，直接从旧 npz 按保留行取子集（与 chunks 严格同序）。

跑法：
    .venv/Scripts/python.exe -m eval.dedupe_chunks --src-index data/index_v5.npz --dst-index data/index_v6.npz
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from app.retrieve import chunks_path_for


def norm(text: str) -> str:
    return re.sub(r"\s+", "", text)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-index", default="data/index_v5.npz")
    ap.add_argument("--dst-index", default="data/index_v6.npz")
    a = ap.parse_args()

    src = Path(a.src_index)
    dst = Path(a.dst_index)
    src_chunks = chunks_path_for(src)

    vectors = np.load(src)["vectors"]
    rows = [json.loads(l) for l in src_chunks.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows) == vectors.shape[0], "索引与 chunks 不配对"

    best: dict[str, int] = {}
    for i, r in enumerate(rows):
        key = norm(r["text"])
        if key not in best:
            best[key] = i
            continue
        j = best[key]
        cand = (r.get("priority", 9), -len(r["text"]), r["chunk_id"])
        cur = (rows[j].get("priority", 9), -len(rows[j]["text"]), rows[j]["chunk_id"])
        if cand < cur:
            best[key] = i

    keep_idx = sorted(best.values())
    dropped = len(rows) - len(keep_idx)

    np.savez(dst, vectors=vectors[keep_idx])
    with open(chunks_path_for(dst), "w", encoding="utf-8") as f:
        for i in keep_idx:
            f.write(json.dumps(rows[i], ensure_ascii=False) + "\n")

    print(f"{src.name}: {len(rows)} 块 → {dst.name}: {len(keep_idx)} 块（去掉 {dropped} 个重复，{100*dropped/len(rows):.1f}%）")
    print(f"写盘：{dst} + {chunks_path_for(dst)}")


if __name__ == "__main__":
    main()
