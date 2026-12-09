"""BM25 索引（中文 2-gram + 英文/型号整词）。

**为什么是 2-gram 而不是 jieba**：
  语料里大量是模型名与参数名（`Qwen2.5-Coder-7B`、`reasoning_effort`、`chunk_size`），
  jieba 会把它们切碎甚至切开；2-gram 不需要词典，对中英混排更稳。
  代价是候选词噪声变大——所以必须做 向量 / BM25 / RRF 三组消融，不能默认它更好。

**为什么单独一个模块**：
  与 embedding 同理，索引只该构建一次。落盘 `data/bm25_<index-stem>.pkl`，
  和 `index_v5.npz` / `chunks_v5.jsonl` 同生命周期（换索引即换 pkl）。

跑法：
    .venv/Scripts/python.exe -m app.bm25 --index data/index_v5.npz
"""
from __future__ import annotations

import pickle
import re
from pathlib import Path

from rank_bm25 import BM25Okapi

from app.retrieve import chunks_path_for, load_index

_ASCII = re.compile(r"[a-z0-9][a-z0-9_.+-]*")
_CJK = re.compile(r"[\u4e00-\u9fff]+")


def tokenize(text: str) -> list[str]:
    """中文按 2-gram，英文/数字/型号按整词（小写）。

    'Qwen2.5-Coder-7B 的切分粒度' ->
        ['qwen2.5-coder-7b', '的切', '切分', '分粒', '粒度']
    """
    text = text.lower()
    tokens = _ASCII.findall(text)
    for run in _CJK.findall(text):
        if len(run) == 1:
            tokens.append(run)
        else:
            tokens.extend(run[i:i + 2] for i in range(len(run) - 1))
    return tokens


def bm25_path_for(index_path: Path) -> Path:
    """data/index_v5.npz -> data/bm25_v5.pkl（与 chunks 同一套命名）"""
    stem = index_path.stem.replace("index", "bm25", 1)
    return index_path.with_name(stem + ".pkl")


def build(index_path: Path = Path("data/index_v5.npz"), force: bool = False) -> Path:
    out = bm25_path_for(index_path)
    if out.exists() and not force:
        print(f"[bm25] 已存在，跳过：{out}")
        return out
    _, chunks = load_index(index_path)
    corpus = [tokenize(c["text"]) for c in chunks]
    bm = BM25Okapi(corpus)
    with open(out, "wb") as f:
        pickle.dump({"bm25": bm, "chunks": chunks}, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[bm25] 建好：{out}  块数={len(chunks)}  平均词数={sum(len(c) for c in corpus)/len(corpus):.0f}")
    return out


_LOAD_CACHE: dict[str, tuple[float, object, list[dict]]] = {}


def load(index_path: Path = Path("data/index_v5.npz")):
    """加载 BM25 模型与块列表（按文件 mtime 缓存，避免每次查询都反序列化 9400 块）。"""
    out = bm25_path_for(index_path)
    if not out.exists():
        build(index_path)
    mtime = out.stat().st_mtime
    hit = _LOAD_CACHE.get(str(index_path))
    if hit and hit[0] == mtime:
        return hit[1], hit[2]
    with open(out, "rb") as f:
        d = pickle.load(f)
    _LOAD_CACHE[str(index_path)] = (mtime, d["bm25"], d["chunks"])
    return d["bm25"], d["chunks"]


def scores(query: str, index_path: Path = Path("data/index_v5.npz")) -> dict[str, float]:
    """全库 BM25 原始分（chunk_id -> score）。

    为什么要这个：单文档检索需要"复用全局统计量"的分数——IDF 仍是全库的，
    生僻型号词权重不变，和全库检索的分数可比（eval.md §39.7）。
    """
    bm, chunks = load(index_path)
    sc = bm.get_scores(tokenize(query))
    return {chunks[i]["chunk_id"]: float(sc[i]) for i in range(len(chunks))}


def search(query: str, top_k: int = 20, index_path: Path = Path("data/index_v5.npz")) -> list[tuple[dict, float]]:
    """返回 [(chunk, score)]，按分数降序。score 是 BM25 原始分（无上界）。"""
    bm, chunks = load(index_path)
    scores = bm.get_scores(tokenize(query))
    order = scores.argsort()[::-1][:top_k]
    return [(chunks[i], float(scores[i])) for i in order if scores[i] > 0]


if __name__ == "__main__":
    import argparse
    import time

    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/index_v5.npz")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    t0 = time.perf_counter()
    build(Path(args.index), force=args.force)
    print(f"[bm25] 耗时 {time.perf_counter()-t0:.1f}s")
    for ch, sc in search("Qwen2.5-Coder 部署", 5, Path(args.index)):
        print(f"  {sc:.2f}  {ch['chunk_id']}")
