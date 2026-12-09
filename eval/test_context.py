"""context.expand / format_for_model 单测。纯函数，不加载模型、不碰索引。

跑法：
    .venv/Scripts/python.exe -I eval/test_context.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.context import build_doc_index, expand, format_for_model, seq_of


def _doc(src: str, n: int, size: int = 200) -> list[dict]:
    return [
        {"chunk_id": f"{src}#{i}", "source": src, "text": f"{src}-{i}-" + "x" * (size - 8)}
        for i in range(n)
    ]


CHUNKS = _doc("a.md", 4) + _doc("b.md", 3) + _doc("c.md", 2)
IDX = build_doc_index(CHUNKS)
BY_ID = {c["chunk_id"]: c for c in CHUNKS}


def ids(pairs):
    return [c["chunk_id"] for c, _ in pairs]


# ---------- 0. build_doc_index 必须按 seq 排序，而不是依赖输入顺序 ----------
shuffled = [CHUNKS[i] for i in (5, 0, 3, 7, 1, 6, 2, 4, 8)]
idx2 = build_doc_index(shuffled)
assert ids([(c, 0) for c in idx2["a.md"]]) == ["a.md#0", "a.md#1", "a.md#2", "a.md#3"], idx2["a.md"]
assert seq_of("no-hash") == 0 and seq_of("x.md#12") == 12

# ---------- 1. 同篇多块命中：去重，无重复 chunk_id ----------
res = [(BY_ID["a.md#1"], 0.90), (BY_ID["a.md#2"], 0.88), (BY_ID["b.md#0"], 0.70)]
out = expand(res, IDX, mode="neighbor", window=1)
got = ids(out)
assert len(got) == len(set(got)), f"扩展后出现重复块: {got}"
assert set(got) == {"a.md#0", "a.md#1", "a.md#2", "a.md#3", "b.md#0", "b.md#1"}, got

# 文档内必须按 seq 升序（不能按分数）
a_part = [c for c, _ in out if c["source"] == "a.md"]
assert [seq_of(c["chunk_id"]) for c in a_part] == [0, 1, 2, 3], a_part

# ---------- 2. window 边界：首块/末块不越界 ----------
first = expand([(BY_ID["a.md#0"], 0.9)], IDX, mode="neighbor", window=1)
assert ids(first) == ["a.md#0", "a.md#1"], ids(first)
last = expand([(BY_ID["a.md#3"], 0.9)], IDX, mode="neighbor", window=1)
assert ids(last) == ["a.md#2", "a.md#3"], ids(last)
# window 大于文档长度也不越界
big = expand([(BY_ID["c.md#1"], 0.9)], IDX, mode="neighbor", window=99)
assert ids(big) == ["c.md#0", "c.md#1"], ids(big)

# ---------- 3. max_chars：只约束扩展块，命中块一个都不能丢 ----------
max_block = max(len(c["text"]) for c in CHUNKS)
FULL_TEXTS = {c["text"] for c in CHUNKS}

# 3a. 预算被命中块吃光 → 只剩命中块，且不切块
o = expand(res, IDX, mode="neighbor", window=1, max_chars=300)
assert {"a.md#1", "a.md#2", "b.md#0"} <= set(ids(o)), f"命中块丢了: {ids(o)}"
assert all(c["text"] in FULL_TEXTS for c, _ in o), "出现被切断的半块"

# 3b. 单命中：总长不超过 命中块 + 预算 + 单块上限
single = [(BY_ID["a.md#0"], 0.9)]
for cap in (300, 450, 10**6):
    o = expand(single, IDX, mode="neighbor", window=1, max_chars=cap)
    total = sum(len(c["text"]) for c, _ in o)
    assert total <= len(single[0][0]["text"]) + cap + max_block, (cap, total)
    assert all(c["text"] in FULL_TEXTS for c, _ in o), "出现被切断的半块"

# 3c. 回归：命中在第 2 篇文档时，预算再小也不能把它吃掉（曾把命中块一起截断）
o = expand([(BY_ID["a.md#0"], 0.9), (BY_ID["a.md#1"], 0.88), (BY_ID["b.md#1"], 0.5)],
           IDX, mode="neighbor", window=1, max_chars=1)
assert "b.md#1" in ids(o), f"命中块被 max_chars 吃掉了: {ids(o)}"

# 3d. 单块就超上限也必须给出（否则会返回空上下文）
tiny = expand([(BY_ID["a.md#0"], 0.9)], IDX, mode="neighbor", window=1, max_chars=1)
assert len(tiny) == 1 and tiny[0][0]["text"] in FULL_TEXTS, tiny

# ---------- 4. mode="none" 原样返回同一对象 ----------
res2 = [(BY_ID["a.md#1"], 0.9)]
none_out = expand(res2, IDX, mode="none")
assert none_out is res2, "none 模式必须原样返回，不能复制或返回 None"

# ---------- 5. 文档间按最高命中分降序 ----------
mixed = [(BY_ID["b.md#0"], 0.50), (BY_ID["a.md#2"], 0.90), (BY_ID["c.md#0"], 0.70)]
order = []
for c, _ in expand(mixed, IDX, mode="neighbor", window=0):
    if c["source"] not in order:
        order.append(c["source"])
assert order == ["a.md", "c.md", "b.md"], order

# ---------- 6. 分数语义 + sources 只含命中块 ----------
out = expand([(BY_ID["a.md#1"], 0.90), (BY_ID["a.md#2"], 0.88)], IDX, mode="neighbor", window=1)
scores = {c["chunk_id"]: s for c, s in out}
assert scores["a.md#1"] == 0.90 and scores["a.md#2"] == 0.88
assert scores["a.md#0"] is None and scores["a.md#3"] is None, "扩展块分数必须是 None"

text, srcs = format_for_model(out)
assert [s["chunk_id"] for s in srcs] == ["a.md#1", "a.md#2"], "sources 混进了扩展块"
assert "同篇补充" in text and "相似度 0.9000" in text

# max_items 兜底
_, srcs12 = format_for_model(expand([(BY_ID["a.md#0"], 0.9)], IDX, mode="full"), max_items=12)
assert len(_) > 0

# ---------- 7. doc_index 里查不到该文档：命中块必须保留 ----------
ghost = [{"chunk_id": "ghost.md#0", "source": "ghost.md", "text": "幽灵文档"}]
o = expand([(ghost[0], 0.5)], IDX, mode="neighbor", window=1)
assert ids(o) == ["ghost.md#0"], ids(o)

# ---------- 8. max_items 截断时必须先保住命中块（回归：曾把命中块连 sources 一起丢掉）----------
many = expand([(BY_ID["a.md#2"], 0.9), (BY_ID["b.md#0"], 0.8), (BY_ID["c.md#1"], 0.7)],
              IDX, mode="neighbor", window=1, max_chars=10**6)
text8, srcs8 = format_for_model(many, max_items=5)
assert len(many) > 5, "构造用例应有超过 5 块"
hit_ids = {"a.md#2", "b.md#0", "c.md#1"}
assert hit_ids <= {s["chunk_id"] for s in srcs8}, f"命中块被 max_items 截掉了: {srcs8}"
assert len(srcs8) == len(hit_ids)
# 顺序不变
assert [s["chunk_id"] for s in srcs8] == ["a.md#2", "b.md#0", "c.md#1"], srcs8
# 正常容量下不受影响
text9, srcs9 = format_for_model(many, max_items=99)
assert len(srcs9) == len(hit_ids)

# ---------- 9. auto 模式：未触发扩展的命中块必须保留 ----------
# 大文档（4 块）+ 命中块够长 + 两路分差大 → 不应扩展，但命中块要在
hits_auto = [(BY_ID["a.md#2"], 0.90), (BY_ID["b.md#1"], 0.60)]   # margin=0.30，块长 199 < 300 会触发
auto_out = expand(hits_auto, IDX, mode="auto", window=1, max_chars=10**6)
assert {"a.md#2", "b.md#1"} <= set(ids(auto_out)), f"auto 丢了命中块: {ids(auto_out)}"

# 构造不触发的场景：块长 ≥300 且文档 >3 块 且 margin 大
BIG = [{"chunk_id": f"big.md#{i}", "source": "big.md", "text": "字" * 400} for i in range(6)]
IDX_BIG = build_doc_index(BIG)
big_hits = [(BIG[2], 0.90), (BIG[3], 0.50)]
o2 = expand(big_hits, IDX_BIG, mode="auto", window=1, max_chars=10**6)
assert ids(o2) == ["big.md#2", "big.md#3"], f"不应扩展却扩了/丢了: {ids(o2)}"
# margin 小 → 触发扩展
o3 = expand([(BIG[2], 0.90), (BIG[3], 0.89)], IDX_BIG, mode="auto", window=1, max_chars=10**6)
assert ids(o3) == ["big.md#1", "big.md#2", "big.md#3", "big.md#4"], ids(o3)

print("全部单测通过（9 组断言）")
