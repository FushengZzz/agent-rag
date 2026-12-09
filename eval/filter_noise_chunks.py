"""清洗 base64 / 不可检索块（§39.10）：Gemma 部署文档 264 块里有 251 块是图像 base64。

判据（保守，只打明显非文本的块）：
  - 文本里存在 >=80 字符的连续 [A-Za-z0-9+/=] 串（base64 / 加密块）；
  - 或整块没有任何中文、也没有 3 个以上连续英文单词（纯符号/乱码）。
保留 chunk_id 不变（去掉的行留空洞），向量按保留行取子集，不重新编码。

跑法：
    .venv/Scripts/python.exe -m eval.filter_noise_chunks \
        --src-index data/index_v6.npz --dst-index data/index_v7.npz
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from app.retrieve import chunks_path_for

_B64RUN = re.compile(r"[A-Za-z0-9+/=]{80,}")
_CJK = re.compile(r"[\u4e00-\u9fff]")
_WORD = re.compile(r"[A-Za-z]{2,}")


def is_noise(text: str) -> bool:
    if _B64RUN.search(text):
        return True
    if len(text) < 100:
        return False
    return not _CJK.search(text) and len(_WORD.findall(text)) < 3


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-index", default="data/index_v6.npz")
    ap.add_argument("--dst-index", default="data/index_v7.npz")
    a = ap.parse_args()
    src, dst = Path(a.src_index), Path(a.dst_index)

    vectors = np.load(src)["vectors"]
    rows = [json.loads(l) for l in chunks_path_for(src).read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows) == vectors.shape[0], "索引与 chunks 不配对"

    keep = [i for i, r in enumerate(rows) if not is_noise(r["text"])]
    dropped = [r for i, r in enumerate(rows) if i not in set(keep)]
    np.savez(dst, vectors=vectors[keep])
    with open(chunks_path_for(dst), "w", encoding="utf-8") as f:
        for i in keep:
            f.write(json.dumps(rows[i], ensure_ascii=False) + "\n")

    from collections import Counter
    print(f"保留 {len(keep)} 块，丢弃 {len(dropped)} 块")
    print("丢弃最多的文档:", Counter(r["source"] for r in dropped).most_common(5))
    print(f"写出 {dst} 与 {chunks_path_for(dst)}")


if __name__ == "__main__":
    main()
