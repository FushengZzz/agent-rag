"""从语料 chunk 反向生成评测题（合成题集）。

为什么这么干：手写 80 题不现实，但从每个 chunk 反向生成问题只要几分钟。
  给定一段内容 → 让模型生成"只能靠这段内容回答"的问题 → gold 天然就是这段 chunk。

**必须知道并写进 README 的偏差**：合成题的措辞接近语料原文，向量检索会偏乐观。
所以这套题**只用于算 MRR / Recall@K 的趋势**，和人工写的 10 题分开报，
绝不混在一起说"准确率 9x%"。

跑法：
    .venv/Scripts/python.exe -m eval.gen_questions --limit 80 --out eval/questions_synth.jsonl
"""
import re
import argparse
import json
from pathlib import Path

from app.llm import MODEL, get_client
from app.retrieve import load_index

GEN_PROMPT = """下面是文档里的一段内容。请为它写一个"用户会自然提出的问题"。

要求：
1. 这个问题**只能靠这段内容回答**，不能靠常识或别的段落。
2. 问题里**不要出现答案本身**（不要抄原文的数字、专有名词）。
3. 用用户的口吻，不要用"根据上述内容"这类考试腔。
4. 不要使用"这个"、"该"、"它"、"其"等代词作主语，必须明确写出具体的名词（例如：把"这个功能怎么用"改为"DeepSeek 的会话标题功能怎么用"）。
5. 一句话，不超过 25 字。
6. 如果这段内容是代码块、表格或 JSON 报文，请提取它的核心意图来提问，不要在问题里包含乱码或代码符号。
7. 只输出问题本身，不要加引号、不要解释。

内容：
{chunk}
"""

_INCOMPLETE = re.compile(r"^(这|那|该|此|它|其|上述|前面|上面)")
_VAGUE_NOUN  = re.compile(r"(这个|那个|该|此)(功能|接口|字段|方法|参数|能力|特性)")

def gen_one(chunk_text: str) -> str:
    """对一个 chunk 生成一个问题，返回问题字符串。

    TODO(你): 调 get_client().chat.completions.create(...)，要点：
      - model=MODEL，messages 用 GEN_PROMPT.format(chunk=chunk_text[:800])
      - temperature 给 **0.7**（不是 0）——要的是措辞多样性，模拟真实用户的不同问法；
        temperature=0 会让 80 个问题长得一模一样，测不出检索的真实难度
      - max_tokens=80
      - 返回 resp.choices[0].message.content.strip()
    """
    client = get_client()
    prompt = GEN_PROMPT.format(chunk=chunk_text[:800])

    resp = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7,
        max_tokens=80,
    )
    content = resp.choices[0].message.content
    return (content or "").strip()

    


def is_bad_question(q: str, chunk_text: str) -> bool:
    """过滤烂题。

    至少挡三类（都很常见）：
      1. 问题里直接抄了 chunk 里的长片段（>=12 字连续重合）→ 检索靠字面匹配就赢，指标虚高
      2. 问题为空或过长（>40 字）
      3. 问题以"根据/上述/该段"开头（考试腔，不像用户问的）

    TODO(你): 实现。第 1 条可用一个滑窗遍历判断。
    """
    q = q.strip()
    if not q or len(q) > 40:
        return True
    bad_prefixs = ("根据", "上述", "该段", "这段话", "文中", "此段")
    if q.startswith(bad_prefixs):
        return True

    window_size = 16
    for i in range(len(q) - window_size +1):
        content = q[i:i + window_size]
        if content in chunk_text:
            return True

    if _INCOMPLETE.match(q) or _VAGUE_NOUN.search(q):
        return True
    return False
    


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=80, help="最多生成多少题")
    ap.add_argument("--out", default="eval/questions_synth.jsonl")
    ap.add_argument("--index", default="data/index_v2.npz")
    args = ap.parse_args()

    vectors, chunks = load_index(Path(args.index))
    print(f"语料块数 {len(chunks)}，目标生成 {args.limit} 题")

    rows = []
    excluded_count = 0
    # 均匀抽样，别只取前 80 个（前 80 个可能全来自同一批文档）
    step = max(1, len(chunks) // args.limit)
    picked = chunks[::step][: args.limit]

    for i, c in enumerate(picked):
        try:
            q = gen_one(c["text"])
        except Exception as e:
            print(f"[skip] {c['chunk_id']}: {type(e).__name__}")
            continue
        base_row = ({
            "id": f"S{i:03d}",
            "group": "synth",
            "question": q,
            # gold 用两个字段：chunk_id 只对当前索引有效，snippet 用于重切分后兜底匹配
            "gold_chunk_id": c["chunk_id"],
            "gold_snippet": c["text"][:60],
            "expected_source": c["source"],
        })
        if is_bad_question(q, c["text"]):
            base_row["excluded"] = "指代不明或低质量"
            excluded_count += 1
            print(f" [excluded] {c['chunk_id']:32s} {q}")
        else:
            print(f"{len(rows)+1:3d} {c['chunk_id']:32s} {q}") 
        rows.append(base_row)

    Path(args.out).write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )
    print(f"\n写出 {len(rows)} 题 → {args.out}")


if __name__ == "__main__":
    main()
