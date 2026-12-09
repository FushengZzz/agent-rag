import os
from dotenv import load_dotenv

load_dotenv()
from sentence_transformers import SentenceTransformer
import numpy as np

EMBED_MODEL = "BAAI/bge-small-zh-v1.5"
model = SentenceTransformer(os.getenv("EMBED_MODEL",EMBED_MODEL))
QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："

def encode_docs(texts: list[str]) -> np.ndarray:
    return model.encode(texts, normalize_embeddings=True)

def encode_query(query: str) -> np.ndarray:
    return model.encode(QUERY_PREFIX + query, normalize_embeddings=True)

_reranker = None

# 精排模型可用环境变量切换（默认沿用 bge-reranker-base，实验结果见 docs/eval.md §25）
RERANK_MODEL = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-base")


def get_reranker():
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder
        kw = {"trust_remote_code": True} if "gte-" in RERANK_MODEL else {}
        _reranker = CrossEncoder(RERANK_MODEL, **kw)
    return _reranker