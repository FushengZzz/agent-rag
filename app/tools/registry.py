"""工具注册表。

两件事：
  1. TOOL_SCHEMAS —— 给模型看的说明书（JSON Schema，模型靠它决定调哪个工具）
  2. TOOL_FUNCS   —— 名字到真实函数的映射，dispatch 用它执行

面试常问：为什么工具描述要写"什么时候该用/不该用"？
因为模型只看这段文字选工具，描述含糊它就会选错。
"""
import re
import os
from app import context as ctxmod
from app.retrieve import load_index, search
from dataclasses import dataclass, field
from pathlib import Path    

@dataclass
class ToolResult:
    content: str
    sources: list[dict] = field(default_factory=list)
    quality: dict | None = None      # 供 agent 判断"要不要换 query 再查一次"

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "search_docs",
            "description": (
                "在本地知识库里做语义检索，返回最相关的若干文本块及其来源。"
                "凡是涉及'文档里怎么说的''某个概念的定义/做法'都要用它。"
                "已知答案在某一份文档里时，传 source 只在该文档内检索。"
                "不要用它做数学计算。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "检索问题，用自然语言，不要只给关键词"},
                    "top_k": {"type": "integer", "description": "返回几条，默认 3，范围 1-10"},
                    "source": {
                        "type": "string",
                        "description": "只看某个文件时填文件名（如 deepseek-safety.md），候选只在该文档内检索。",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calc",
            "description": (
                "计算数学表达式，支持 + - * / ** 与括号。"
                "只在需要精确数值时使用；涉及文档内容的问题不要用它。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "如 '(450-50)*3'，只能包含数字和运算符"},
                },
                "required": ["expression"],
            },
        },
    },
]

# 懒加载：工具第一次被调用时才读索引，避免 import 阶段就吃 IO
_INDEX = Path(os.getenv("AGENT_INDEX", "data/index.npz"))
_INDEX_CACHE =None
def _get_index():
    global _INDEX_CACHE
    if _INDEX_CACHE is None:
        _INDEX_CACHE = load_index(_INDEX)
    return _INDEX_CACHE


# 上下文扩展开关：和 AGENT_INDEX 同一套模式，**import 时读一次**（进程内改无效）
EXPAND_MODE = os.getenv("AGENT_EXPAND", "none")            # none | neighbor | full
EXPAND_WINDOW = int(os.getenv("AGENT_EXPAND_WINDOW", "1"))
EXPAND_MAX_CHARS = int(os.getenv("AGENT_EXPAND_MAX_CHARS", "2000"))

# 检索模式：vector（纯向量）| bm25（纯 BM25）| rrf（混合）
# 与 AGENT_EXPAND 同一套 env 模式，import 时读一次
RETRIEVAL = os.getenv("AGENT_RETRIEVAL", "vector")
RRF_RECALL_N = int(os.getenv("AGENT_RRF_RECALL_N", "50"))
# 精排：0=关（向量直出）| 1=全量精排 | 阈值条件精排（v6 重扫结果：0.75 帕累托最优）
RERANK = os.getenv("AGENT_RERANK", "0")
RERANK_THRESHOLD = float(os.getenv("AGENT_RERANK_THRESHOLD", "0.75"))
# RRF 路径先融合多少条再精排。
# 2026-12-08 决策：采用 20→5，但前提是精排读全文（rerank.MAX_DOC_CHARS=1000）。
# 之前 5→20 失败的两个机制：300 字截断使 gold 在精排里"不可见"（H45），
# 以及题面缺主语导致同主题块互相挤占（H32）。前者已修，后者按题目有效性修正（eval.md §33）。
RERANK_RECALL_N = int(os.getenv("AGENT_RERANK_RECALL_N", "20"))
# 单文档检索的"无依据"出口：精排 top1 低于阈值 → 直接回复"该文档没有相关段落"。
# 实测无增益（prompt 层本来就会拒答，见 eval.md §40），默认关；quality.rerank_top1 仍保留可观测。
DOC_RERANK_MIN = float(os.getenv("AGENT_DOC_RERANK_MIN", "0"))
# 来源软先验：给 official/self 的余弦分加 alpha（0 关闭）。实测 0.08 最优，见 eval.md §17
PRIOR_ALPHA = float(os.getenv("AGENT_PRIOR", "0.08"))

_DOC_INDEX = None
def _get_doc_index(chunks):
    global _DOC_INDEX
    if _DOC_INDEX is None:
        _DOC_INDEX = ctxmod.build_doc_index(chunks)
    return _DOC_INDEX


_ENTITY = re.compile(r"[A-Za-z][A-Za-z0-9_.\-]{2,}")


def _retrieval_quality(query: str, vectors, chunks, hits) -> dict:
    """首轮检索的可信度信号（供条件重试用）。

    - top1/margin：向量余弦的绝对高度与 top1-top2 间隔
    - entity_cov：query 里的型号/参数名在命中块中的覆盖率（N09 那类"型号没进候选"最可靠）
    - n：命中块数
    """
    import numpy as np
    from app.embedding import encode_query
    qv = encode_query(query)
    s = vectors @ qv
    top1 = float(s.max()) if len(s) else 0.0
    top2 = float(np.partition(s, -2)[-2]) if len(s) > 1 else 0.0
    ents = sorted({e.lower() for e in _ENTITY.findall(query)})
    blob = " ".join(c["text"] for c, _ in hits).lower()
    cov = sum(1 for e in ents if e in blob) / len(ents) if ents else 1.0
    return {"top1": round(top1, 4), "margin": round(top1 - top2, 4),
            "entity_cov": round(cov, 2), "n": len(hits)}


def _resolve_source(source: str, chunks: list[dict]) -> tuple[str | None, list[str]]:
    """把模型给的文件名解析成真实来源：精确 → 忽略大小写/空格/路径 → difflib 近似。

    返回 (解析结果 | None, 近似候选)。宁可返回 None 也不要猜错文档——
    限定到错的文档比不限定更糟（会把别的文档的答案当依据）。
    """
    import difflib

    names = sorted({c["source"] for c in chunks})
    if source in names:
        return source, []

    def key(s: str) -> str:
        s = s.replace("\\", "/").split("/")[-1].strip().lower()
        return s

    k = key(source)
    same = [n for n in names if key(n) == k]
    if len(same) == 1:
        return same[0], []
    if len(same) > 1:
        return None, same[:5]

    stem = [n for n in names if key(n).rsplit(".", 1)[0] == k.rsplit(".", 1)[0]]
    if len(stem) == 1:
        return stem[0], []

    near = difflib.get_close_matches(source, names, n=3, cutoff=0.75)
    if len(near) == 1:
        return near[0], []
    return None, near or difflib.get_close_matches(source, names, n=3, cutoff=0.4)


def search_docs(query: str, top_k: int = 3, source: str | None = None) -> ToolResult:
    """检索并把结果拼成给模型读的文本，必须带来源，方便它标注引用。

    输出形如：
        [1] 来源 rag-faq.md（相似度 0.7000）
        召回不准，先查哪一步……

        [2] 来源 rag-faq.md（同篇补充）
        ……

    AGENT_EXPAND=none 时走原路径（expand 原样返回），A/B 只差一个环境变量。

    source 非空时只在指定文档的块内排名；BM25 仍用**全库统计量**（IDF/avgdl），
    因此分数与全库检索可比、生僻型号词权重不降（eval.md §39.7）。
    """
    vectors, chunks = _get_index()
    from app.filters import search_with_prior

    doc_i = None
    if source:
        resolved, near = _resolve_source(source, chunks)
        if resolved is None:
            return ToolResult(content=f"错误：找不到文件 {source}。相近的文件名：{near or '无'}", sources=[])
        source = resolved
        doc_i = [i for i, c in enumerate(chunks) if c["source"] == source]

    if doc_i is not None:
        from app.embedding import encode_query
        from app.hybrid import rrf_merge
        raw = vectors[doc_i] @ encode_query(query)
        boost = {True: PRIOR_ALPHA, False: 0.0}
        vec_hits = sorted(
            ((chunks[i], float(raw[j]) + boost[chunks[i].get("source_type") in {"official", "self"}])
             for j, i in enumerate(doc_i)),
            key=lambda x: -x[1],
        )
        if RETRIEVAL == "bm25":
            from app import bm25
            bs = bm25.scores(query, _INDEX)
            hits = sorted(((chunks[i], bs.get(chunks[i]["chunk_id"], 0.0)) for i in doc_i),
                          key=lambda x: -x[1])
        elif RETRIEVAL == "rrf":
            from app import bm25
            bs = bm25.scores(query, _INDEX)
            bm_hits = sorted(((chunks[i], bs.get(chunks[i]["chunk_id"], 0.0)) for i in doc_i),
                             key=lambda x: -x[1])
            pool = max(top_k, RERANK_RECALL_N) if RERANK != "0" else top_k
            hits = rrf_merge([vec_hits[:RRF_RECALL_N], bm_hits[:RRF_RECALL_N]], top_k=pool)
        else:
            hits = vec_hits[:top_k]
        conf = float(raw.max()) if len(raw) else 0.0     # 与全库同尺度：原始余弦
    elif RETRIEVAL == "bm25":
        from app import bm25
        hits = bm25.search(query, top_k, _INDEX)
    elif RETRIEVAL == "rrf":
        from app import bm25
        from app.hybrid import rrf_merge
        vec_hits = search_with_prior(query, vectors, chunks, RRF_RECALL_N,
                                     alpha=PRIOR_ALPHA, index_path=_INDEX)
        bm_hits = bm25.search(query, RRF_RECALL_N, _INDEX)
        # 精排窗口：先融合 RERANK_RECALL_N 条，精排后再取 top_k。
        # 20→5 的前提是精排读全文；AGENT_RERANK_RECALL_N=5 可退回"只排序"模式。
        pool = max(top_k, RERANK_RECALL_N) if RERANK != "0" else top_k
        hits = rrf_merge([vec_hits, bm_hits], top_k=pool)
    else:
        hits = search_with_prior(query, vectors, chunks, top_k,
                                 alpha=PRIOR_ALPHA, index_path=_INDEX)

    # 精排（可选）：向量/BM25/RRF 出来后再精排一次，避免三条路径各写一遍
    #
    # 注意：T 是用**向量余弦分**标定的（eval/scan_threshold.py），
    # 而 RRF 的融合分是 1/(k+rank) 量级（≈0.03），拿它比 0.75 会永远"不自信"→ 从不跳过。
    # 所以置信度必须取向量侧 top-1 余弦，而不是融合分。
    if doc_i is None and RETRIEVAL == "rrf" and RERANK == "threshold":
        # 门控必须用**原始**余弦，不能用带先验的分数（先验 +0.08 会把"自信"整体抬高）
        from app.embedding import encode_query
        conf = float((vectors @ encode_query(query)).max())
    elif doc_i is None:
        conf = vec_hits[0][1] if RETRIEVAL == "rrf" and vec_hits else (hits[0][1] if hits else 0.0)
    # 单文档检索必须拿到可比的证据分：门控（省时延）在文档内不适用，一律精排
    if doc_i is not None and RERANK != "0":
        from app.rerank import rerank as _rerank
        hits = _rerank(query, hits, top_k)
    elif RERANK == "1" or (RERANK == "threshold" and conf < RERANK_THRESHOLD):
        from app.rerank import rerank as _rerank
        if RETRIEVAL == "rrf":
            hits = _rerank(query, hits, top_k)
        else:
            hits = search(query, vectors, chunks, top_k, index_path=_INDEX,
                          use_rerank=True, rerank_threshold=None)
    else:
        # 未精排（RERANK=0 或门控跳过）：融合时可能多召了 RERANK_RECALL_N 条，这里截回 top_k
        hits = hits[:top_k]
    expanded = ctxmod.expand(
        hits, _get_doc_index(chunks), EXPAND_MODE, EXPAND_WINDOW, EXPAND_MAX_CHARS
    )
    text, srcs = ctxmod.format_for_model(expanded)
    quality = _retrieval_quality(query, vectors, chunks, hits)
    if doc_i is not None and RERANK != "0" and hits:
        rr = float(hits[0][1])
        quality["rerank_top1"] = round(rr, 4)
        quality["evidence"] = rr >= DOC_RERANK_MIN
        if rr < DOC_RERANK_MIN:
            return ToolResult(
                content=(f"在 {source} 里没有找到与该问题相关的段落"
                         f"（最高匹配分 {rr:.3f}，阈值 {DOC_RERANK_MIN}）。"
                         "如果问题不限于这一篇，可不加 source 再检索。"),
                sources=[], quality=quality,
            )
    return ToolResult(content=text, sources=srcs, quality=quality)


_ALLOWED = re.compile(r"^[0-9+\-*/().\s]+$")
def calc(expression: str) -> ToolResult:
    """计算表达式，返回结果字符串。

    ⚠️ 不要用裸 eval —— 模型可能传 '__import__("os").system(...)' 进来。
    允许的做法：白名单字符校验（只留数字和 +-*/(). 空格），或者用 ast 解析后只放行
    允许的节点类型。这一步就是"参数校验"，是面试会问的点。

    TODO(你): 实现。
    """
    if not _ALLOWED.fullmatch(expression):
        return ToolResult(content="错误：表达式含非法字符")
    try:
        return ToolResult(content=str(eval(expression)))
    except ZeroDivisionError:
        return ToolResult(content="错误：除数为零")
    except SyntaxError:
        return ToolResult(content="错误：表达式语法不正确")
    except Exception as e:
        return ToolResult(content=f"错误：{type(e).__name__}")


TOOL_FUNCS = {
    "search_docs": search_docs,
    "calc": calc,
}


def dispatch(name: str, args: dict) -> ToolResult:
    """统一执行入口。

    三件事：
      1. 名字不在 TOOL_FUNCS 里 → 返回错误文本（不要抛异常，让模型知道并换路）
      2. 执行时任何异常 → 捕获，把错误信息作为结果返回给模型
      3. 结果过长 → 截断（工具返回几千字会一次把上下文吃掉）

    这样设计的原因：工具的失败应该是"模型能看见的一条消息"，而不是让整个进程崩掉。
    """
    func = TOOL_FUNCS.get(name)
    if func is None:
        return ToolResult(content=f"错误：没有名为 {name} 的工具，可用工具：{list(TOOL_FUNCS)}")

    try:
        result = func(**args)
    except TypeError as e:
        return ToolResult(content=f"错误：参数不匹配（{e}），请检查参数名和类型后重试")
    except Exception as e:
        return ToolResult(content=f"错误：工具 {name} 执行失败（{type(e).__name__}: {e}），请换一种方式或直接回答")

    content = result.content
    if len(content) > 2000:
        content = content[:2000] + "\n……（内容过长已截断）"
    return ToolResult(content=content, sources=result.sources, quality=result.quality)
