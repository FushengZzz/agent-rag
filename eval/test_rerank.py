from pathlib import Path
from app.retrieve import load_index, search

# 1. 选一个你熟悉的 Query
query = "怎么开启安全校验？"  # 建议选一个你之前测过、知道正确答案在哪的题
index_path = "data/index_v2.npz"

# 2. 加载索引
vectors, chunks = load_index(Path(index_path))

print(f"\n=== Query: {query} ===")

# 3. 跑【无 Rerank】的结果
print("\n--- 无 Rerank (纯向量) ---")
res_norerank = search(query, vectors, chunks, k=5, use_cache=False, use_rerank=False)
for i, (chunk, score) in enumerate(res_norerank, 1):
    # 打印前 40 个字符，方便肉眼对比
    print(f"{i}. 分数: {score:.4f} | ID: {chunk['chunk_id']} | 文本: {chunk['text'][:40].replace(chr(10), ' ')}...")

# 4. 跑【有 Rerank】的结果
print("\n--- 有 Rerank (Cross-Encoder) ---")
res_rerank = search(query, vectors, chunks, k=5, use_cache=False, use_rerank=True)
for i, (chunk, score) in enumerate(res_rerank, 1):
    print(f"{i}. 分数: {score:.4f} | ID: {chunk['chunk_id']} | 文本: {chunk['text'][:40].replace(chr(10), ' ')}...")