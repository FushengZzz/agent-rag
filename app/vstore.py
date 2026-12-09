"""向量库封装：Chroma 持久化 + metadata filter（P3）。

**为什么上 Chroma，理由不是"快"**（实测 1 万块 numpy 只要 9.32ms / 19.5MB）：
  1. 原生 metadata filter（`where`）——C 类"来源污染"要靠 `source_type in (...)` 才能治；
     numpy 里得自己维护 id→元数据映射再手写 mask，等于重写一遍向量库最基础的功能。
  2. 增量 upsert——672 篇新增不必全量重建；10 万块时全量编码不可接受。
  3. 持久化 + 每套索引一个 collection——不用再管 `index.npz` 与 `chunks.jsonl` 的配对。

**必须保留 numpy 作为对照组**：否则"换库换来什么"无法回答（见 eval/verify_vstore.py）。

**为什么不重新编码**：直接复用 `index_v5.npz` 里的向量入库，
  这样两个后端的检索结果可以逐位对比，任何差异都只能来自库本身。

跑法：
    .venv/Scripts/python.exe -m app.vstore --index data/index_v5.npz
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import chromadb
from chromadb.config import Settings

from app.retrieve import load_index

DB_DIR = Path("data/chroma")
# HNSW 默认 search_ef 太小，1 万块下 ANN 会漏掉精确检索的 top-1（实测 -1.4pp）。
# 调到 200 后与 numpy 精确检索的 top-10 完全一致（见 eval/verify_vstore.py）。
SEARCH_EF = 500
_SPACE = {"hnsw:space": "cosine", "hnsw:search_ef": SEARCH_EF}


def _client() -> chromadb.PersistentClient:
    return chromadb.PersistentClient(path=str(DB_DIR), settings=Settings(anonymized_telemetry=False))


def collection_name(index_path: Path) -> str:
    """data/index_v5.npz -> chunks_v5"""
    return index_path.stem.replace("index", "chunks", 1)


def build(index_path: Path = Path("data/index_v5.npz"), force: bool = False, batch: int = 1000) -> dict:
    vectors, chunks = load_index(index_path)
    client = _client()
    name = collection_name(index_path)
    if force:
        try:
            client.delete_collection(name)
        except Exception:
            pass
    col = client.get_or_create_collection(name=name, metadata=_SPACE)

    already = col.count()
    if already == len(chunks) and not force:
        print(f"[vstore] {name} 已是 {already} 条，跳过（--force 重建）")
        return {"collection": name, "count": already, "seconds": 0.0}

    t0 = time.perf_counter()
    for i in range(0, len(chunks), batch):
        part = chunks[i:i + batch]
        col.add(
            ids=[c["chunk_id"] for c in part],
            embeddings=vectors[i:i + batch].tolist(),
            documents=[c["text"] for c in part],
            metadatas=[{
                "source": c["source"],
                "source_type": c.get("source_type", "unknown"),
                "priority": int(c.get("priority", 9)),
                "seq": int(c["chunk_id"].rsplit("#", 1)[-1]) if "#" in c["chunk_id"] else 0,
            } for c in part],
        )
    secs = time.perf_counter() - t0
    print(f"[vstore] 建成 {name}：{col.count()} 条，{secs:.1f}s（向量复用 npz，未重新编码）")
    return {"collection": name, "count": col.count(), "seconds": round(secs, 1)}


def get(index_path: Path = Path("data/index_v5.npz")) -> chromadb.Collection:
    name = collection_name(index_path)
    col = _client().get_or_create_collection(name=name, metadata=_SPACE)
    if col.count() == 0:
        build(index_path)
        col = _client().get_collection(name)
    return col


def query(
    q_vec,
    k: int = 20,
    index_path: Path = Path("data/index_v5.npz"),
    where: dict | None = None,
) -> list[tuple[dict, float]]:
    """返回 [(chunk_dict, 相似度)]，按相似度降序，与 numpy 的 search() 同形。"""
    col = get(index_path)
    res = col.query(query_embeddings=[list(map(float, q_vec))], n_results=k,
                    where=where, include=["metadatas", "documents", "distances"])
    out = []
    for cid, doc, meta, dist in zip(res["ids"][0], res["documents"][0],
                                    res["metadatas"][0], res["distances"][0]):
        chunk = {
            "chunk_id": cid,
            "source": meta["source"],
            "source_type": meta["source_type"],
            "priority": meta["priority"],
            "text": doc,
        }
        out.append((chunk, 1.0 - float(dist)))   # cosine distance -> 相似度
    return out


def upsert_chunks(new_chunks: list[dict], new_vectors, index_path: Path = Path("data/index_v5.npz")) -> float:
    """增量写入（新文档），返回耗时秒数。"""
    col = get(index_path)
    t0 = time.perf_counter()
    col.add(
        ids=[c["chunk_id"] for c in new_chunks],
        embeddings=[list(map(float, v)) for v in new_vectors],
        documents=[c["text"] for c in new_chunks],
        metadatas=[{"source": c["source"], "source_type": c.get("source_type", "unknown"),
                    "priority": int(c.get("priority", 9)), "seq": 0} for c in new_chunks],
    )
    return time.perf_counter() - t0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/index_v5.npz")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    info = build(Path(a.index), force=a.force)

    # 冒烟：一次带 filter 的查询
    from app import bm25  # noqa: F401  （确认同目录模块可导入）
    from app.embedding import encode_query

    q = "deepseek-v4-pro 支持图像理解吗"
    for tag, where in (("全库", None),
                       ("official+textbook+self", {"source_type": {"$in": ["official", "textbook", "self"]}})):
        hits = query(encode_query(q), 3, Path(a.index), where=where)
        print(f"\n[{tag}]")
        for ch, sc in hits:
            print(f"  {sc:.4f}  {ch['chunk_id']}  ({ch['source_type']})")
