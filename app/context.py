"""同文档块扩展（small-to-big）。

**为什么需要它**
10000 块时实测：块级 R@5 = 79.17%，但"任一块来自正确文档"的文档级 top-5 = 87.50%。
差的那 8.33pp 全是"文档找对了、块找错了"——比如
「回答引用来源时 text 块带什么字段」命中 web-tools#3（流式细节）而不是 #2（定义+JSON 样例）。

这类失败任何排序手段都救不了（gold 与干扰块同篇、语义高度相关），
但"把命中块的同篇相邻块一起给模型"就能解决——模型看到 #2 就知道字段名了。

**放在哪一层**
     search()               保持纯检索，只返回排好序的 (chunk, score)
        ↓
     expand()               ← 本文件，纯函数
        ↓
     registry.search_docs() 拼成给模型的文本

绝不能塞进 search()：run_eval 也用 search() 测 L1，
混进去之后"检索变好"和"上下文变宽"就永久无法归因。

**排序规则（容易写错，这里先定死）**
1. 命中的块按 source 分组，每组取最大分数作为该文档的相关性
2. 文档之间按相关性降序（最相关的文档排在前面）
3. 文档内部按 chunk 序号升序（**不能按分数**，否则模型读到乱序正文）
4. 全局按 max_chars 顺序累加截断，超了就停（不切碎单个块）
"""

from __future__ import annotations


def seq_of(chunk_id: str) -> int:
    """从 chunk_id 里取序号。`deepseek-web-tools.md#12` -> 12。

    取不到就返回 0（宁可不排序，也不要抛异常把检索拖死）。
    """
    try:
        return int(chunk_id.rsplit("#", 1)[1])
    except (IndexError, ValueError):
        return 0


def build_doc_index(chunks: list[dict]) -> dict[str, list[dict]]:
    """构建 source -> 按序号排好序的块列表。

    只算一次，之后缓存复用（见 registry 里的 _DOC_INDEX）。

    按 source 分组后**按 seq_of 排序**：chunks.jsonl 的行序恰好也是按文件名、
    按块序排的，看上去"本来就对"，但那是 ingest 的副作用，不是契约。
    """
    doc_index: dict[str, list[dict]] = {}
    for chunk in chunks:
        doc_index.setdefault(chunk["source"], []).append(chunk)
    for blocks in doc_index.values():
        blocks.sort(key=lambda c: seq_of(c["chunk_id"]))
    return doc_index


# auto 模式的三个触发条件（依据 L2 实测：无脑扩展让答案命中率 65% → 45%）
AUTO_MARGIN = 0.03      # top-1 与 top-2 的分数差小于此值 → 检索没把握
AUTO_MAX_BLOCKS = 3     # 文档本身很薄（≤3 块）→ 整篇补上成本低
AUTO_MIN_CHARS = 150    # 命中块很短（实测块长中位 331，<150 的只占 13%；原定 300 有 42% 命中，门槛形同虚设）


def _should_expand(cid: str, i: int, blocks: list[dict], scored: dict[str, float], margin: float) -> bool:
    if margin < AUTO_MARGIN:
        return True
    if len(blocks) <= AUTO_MAX_BLOCKS:
        return True
    return len(blocks[i].get("text", "")) < AUTO_MIN_CHARS


def expand(
    results: list[tuple[dict, float]],
    doc_index: dict[str, list[dict]],
    mode: str = "neighbor",
    window: int = 1,
    max_chars: int = 2000,
) -> list[tuple[dict, float | None]]:
    """把命中块扩展成同篇相邻块 / 整篇。

    参数：
      results   search() 的原始返回 [(chunk, score), ...]，已按分数降序
      doc_index build_doc_index() 的结果
      mode      "none" 原样返回 | "neighbor" 取 i-window..i+window | "full" 整篇
                "auto" 只在三种情况下扩展（见 _should_expand），其余与 none 相同
      window    neighbor 模式的半径（1 表示前后各 1 块）
      max_chars 扩展后总字符上限（按累加顺序截断）

    返回 [(chunk, score)]：
      - **命中块**：score 保持原值
      - **扩展块**：score 为 None（它不是因为相似度被选中的，别伪装成分数）

    要求：
      1. mode == "none" 直接返回原 results（保字段类型一致，别返回 None）
      2. 同篇多块命中要**去重**（按 chunk_id），否则同一段会被重复喂给模型
      3. 文档间按"该文档内最高命中分"降序；文档内按 seq 升序
      4. 累加超过 max_chars 就停止追加**扩展块**（保留已加完的整块，不切半块）；
         命中块不受此限制——它们就是检索结果本身，被截断意味着"检索到的内容没给模型看"
      5. 文档在 doc_index 里找不到时跳过扩展，但**命中块本身必须保留**
    """
    if mode == "none":
        # 要求 1：原样返回。不是 None、也不是深拷贝——A/B 两组的下游代码完全一致。
        return results

    # 1. 按 source 分组，命中去重（要求 2），并记录该文档的最高命中分（要求 3）
    by_source: dict[str, dict[str, float]] = {}      # source -> {chunk_id: score}
    hit_chunks: dict[str, dict] = {}                 # chunk_id -> chunk
    for chunk, score in results:
        src = chunk["source"]
        cid = chunk["chunk_id"]
        hit_chunks[cid] = chunk
        slot = by_source.setdefault(src, {})
        # 同篇多次命中：保留该块最高分
        if cid not in slot or score > slot[cid]:
            slot[cid] = float(score)

    doc_order = sorted(
        by_source.items(),
        key=lambda kv: -max(kv[1].values()),          # 文档间：最高命中分降序
    )

    margin = (results[0][1] - results[1][1]) if len(results) > 1 else 1.0

    expanded: list[tuple[dict, float | None]] = []
    # 预算是留给扩展块的：先把命中块的总长扣掉，命中块永不被截断
    hit_total = sum(len(c["text"]) for c in hit_chunks.values())
    budget = max(0, max_chars - hit_total)
    used = 0
    for src, scored in doc_order:
        blocks = doc_index.get(src)
        if not blocks:
            # 要求 5：索引里查不到这篇，跳扩展，但命中块本身必须保留
            for cid, score in sorted(scored.items(), key=lambda kv: seq_of(kv[0])):
                expanded.append((hit_chunks[cid], score))
            continue

        pos = {b["chunk_id"]: i for i, b in enumerate(blocks)}

        if mode == "full":
            picked = list(blocks)
        elif mode in ("neighbor", "auto"):
            keep: set[str] = set()
            for cid in scored:
                i = pos.get(cid)
                if i is None:
                    continue
                if mode == "auto" and not _should_expand(cid, i, blocks, scored, margin):
                    # 不扩展，但**命中块本身必须保留**（曾把整篇丢掉的 bug）
                    keep.add(cid)
                    continue
                lo = max(0, i - window)               # 要求：命中第一块时不能越界
                hi = min(len(blocks), i + window + 1)
                for b in blocks[lo:hi]:
                    keep.add(b["chunk_id"])
            # 文档内按 seq 升序（文档顺序），不按分数——否则模型读到乱序正文
            picked = [b for b in blocks if b["chunk_id"] in keep]
        else:
            raise ValueError(f"未知的 expand mode: {mode!r}（应为 none / neighbor / auto / full）")

        for b in picked:
            is_hit = b["chunk_id"] in scored
            if not is_hit:
                text_len = len(b["text"])
                if used + text_len > budget:
                    continue          # 预算用尽：跳过扩展块，但后面文档的命中块照给
                used += text_len
            expanded.append((b, scored.get(b["chunk_id"])))   # 命中块带分，扩展块为 None

    return expanded


def format_for_model(
    expanded: list[tuple[dict, float | None]], max_items: int = 12
) -> tuple[str, list[dict]]:
    """拼成给模型读的文本，并返回引用来源列表。

    输出形如：
        [1] 来源 deepseek-web-tools.md（相似度 0.6950）
        ## 引用
        回答引用了来源时……

        [2] 来源 deepseek-web-tools.md（同篇补充）
        - 流式输出时，每条引用通过当前 text 块上的 citations_delta 事件下发。

    关键规则：
      - **只有命中块进来源列表**（sources）；扩展块的 source 不进——
        否则答案会标出一堆无关引用，看起来像幻觉
      - 扩展块标"同篇补充"，不要编一个相似度分数
      - max_items 兜底，防止 full 模式塞进来几十块

    返回 (text, sources)。
    """
    # max_items 兜底时**先保命中块**：命中块是检索结果，被截掉等于没给模型看；
    # 要截就截扩展块（从后往前），顺序保持不变。
    n_hits = sum(1 for _, s in expanded if s is not None)
    if len(expanded) > max_items and n_hits <= max_items:
        filler_budget = max_items - n_hits
        kept = []
        for pair in expanded:
            if pair[1] is None:
                if filler_budget > 0:
                    kept.append(pair)
                    filler_budget -= 1
            else:
                kept.append(pair)
        expanded = kept
    else:
        expanded = expanded[:max_items]

    parts: list[str] = []
    sources: list[dict] = []
    for i, (chunk, score) in enumerate(expanded, 1):
        if score is None:
            label = "同篇补充"          # 扩展块不编分数
        else:
            label = f"相似度 {score:.4f}"
            # 只有命中块进来源列表：扩展块进去会让答案标出没引用的文件
            sources.append(
                {"chunk_id": chunk["chunk_id"], "source": chunk["source"], "score": score}
            )
        parts.append(f"[{i}] 来源 {chunk['source']}（{label}）\n{chunk['text']}")
    return "\n\n".join(parts), sources


if __name__ == "__main__":
    # 自测：造 3 篇文档、命中第 2 块，看扩展是否正确
    from pathlib import Path
    from app.retrieve import load_index, search

    vectors, chunks = load_index(Path("data/index_v5.npz"))
    idx = build_doc_index(chunks)
    hits = search("回答引用来源时 text 块带什么字段", vectors, chunks, 3)
    print("命中：", [(c["chunk_id"], round(s, 3)) for c, s in hits])
    for mode in ("none", "neighbor", "full"):
        out = expand(hits, idx, mode=mode)
        print(f"\n== mode={mode}  块数={len(out)}  字符={sum(len(c['text']) for c, _ in out)}")
        text, srcs = format_for_model(out)
        print(text[:400])
        print("sources:", [s["chunk_id"] for s in srcs])
