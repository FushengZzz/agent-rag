"""检索延迟实测：README 指标总表里"单次检索 p50"的复现脚本。

跑法（在项目根目录）：
    .venv/Scripts/python.exe eval/measure_latency.py

输出三段：索引形状、encode_query 耗时、numpy 余弦耗时。
"""
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.embedding import encode_query

INDEX = Path("data/index_v2.npz")

vecs = np.load(INDEX)["vectors"]
print(f"index: {vecs.shape}")

queries = [
    "RAG 切分粒度怎么定",
    "rerank 先召回多少条再精排",
    "DeepSeek temperature 参数范围",
    "FastAPI 的 web 部分基于哪个库",
    "Agent 长期记忆需要哪些环节",
] * 4  # 20 次

enc_ms, mm_ms = [], []
for q in queries:
    t0 = time.perf_counter()
    v = encode_query(q)
    t1 = time.perf_counter()
    scores = vecs @ v
    t2 = time.perf_counter()
    enc_ms.append((t1 - t0) * 1000)
    mm_ms.append((t2 - t1) * 1000)

print(f"encode_query: mean={statistics.mean(enc_ms):.1f}ms  p50={statistics.median(enc_ms):.1f}ms  min={min(enc_ms):.1f}ms")
print(f"余弦(全量 matmul): mean={statistics.mean(mm_ms):.2f}ms  max={max(mm_ms):.2f}ms")
print(f"单次检索合计 p50: {statistics.median(enc_ms) + statistics.median(mm_ms):.1f}ms")
