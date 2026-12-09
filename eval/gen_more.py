"""扩充题集：按来源分层生成"好题"。

三条硬约束（针对旧集的三个问题）：
  1. **允许术语**：产品名/型号/参数名可以照用（这正是 BM25 的价值，不禁止）；
  2. **禁止照抄描述句**：只统计"去掉英文术语后的汉字 2-gram 重合"，要求 ≤0.30（旧集中位 0.36）；
  3. **按来源分层**：official/textbook/tutorial/note 各出一批，保证"来源治理"的结论在两套题上都能验。

跑法：
    .venv/Scripts/python.exe -m eval.gen_more
"""
from __future__ import annotations

import json
import random
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from eval.gen_questions import get_client, is_bad_question  # 复用已有判定
from app.llm import MODEL

PROMPT = """下面是技术文档中的一段内容。请为它写一个用户会自然提出的问题。

要求：
1. 这个问题只能靠这段内容回答。
2. **允许**保留其中的产品名、模型名、参数名、接口名（例如 deepseek-v4-pro、temperature、FastAPI）。
3. 但**不要照抄原文的描述性句子**——换说法、换语序、换提问角度，避免与原文大段用词相同。
4. 用用户口吻，不要"这段/该文档/上述/它/其"作主语，要写明具体对象。
5. 一句话，8–28 字。只输出问题本身。

内容：
{chunk}
"""

QUOTA = {"official": 40, "textbook": 30, "tutorial": 25, "note": 25}
DESC_MAX = 0.30
ENT = re.compile(r"[A-Za-z0-9_.+\-]+")


def desc_2gram(s: str) -> set[str]:
    s = ENT.sub("", s)
    s = re.sub(r"[^\u4e00-\u9fff]", "", s)
    return {s[i:i + 2] for i in range(len(s) - 1)}


def desc_overlap(q: str, chunk: str) -> float:
    a, b = desc_2gram(q), desc_2gram(chunk)
    return len(a & b) / max(len(a), 1)


def gen_one(chunk: str) -> str:
    resp = get_client().chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": PROMPT.format(chunk=chunk[:800])}],
        temperature=0.8,
        max_tokens=80,
    )
    return (resp.choices[0].message.content or "").strip().strip('"').strip("“”")


def main() -> None:
    rows = [json.loads(l) for l in Path("data/chunks_v6.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    used = {json.loads(l)["gold_chunk_id"] for l in Path("eval/questions_synth4.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    used |= {json.loads(l)["gold_chunk_id"] for l in Path("eval/questions_strat.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}

    pool: dict[str, list[dict]] = {}
    for r in rows:
        if r["chunk_id"] in used or not (200 <= len(r["text"]) <= 600):
            continue
        pool.setdefault(r.get("source_type", "unknown"), []).append(r)

    random.seed(2026)
    tasks = []
    for st, n in QUOTA.items():
        cands = pool.get(st, [])
        random.shuffle(cands)
        tasks += [(st, c) for c in cands[: n * 3]]   # 多取候选，被拒后补位

    def work(item):
        st, c = item
        for _ in range(2):
            try:
                q = gen_one(c["text"])
            except Exception:
                continue
            if not q or len(q) > 40 or len(q) < 8:
                continue
            if is_bad_question(q, c["text"]):
                continue
            if desc_overlap(q, c["text"]) > DESC_MAX:
                continue
            return {"source_type": st, "chunk": c, "question": q, "overlap": round(desc_overlap(q, c["text"]), 2)}
        return None

    results: list[dict] = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        for r in ex.map(work, tasks):
            if r:
                results.append(r)

    # 按配额截断
    out, kept = [], {k: 0 for k in QUOTA}
    for r in results:
        st = r["source_type"]
        if kept[st] >= QUOTA[st]:
            continue
        kept[st] += 1
        out.append({
            "id": f"M{len(out)+1:03d}",
            "group": "more",
            "question": r["question"],
            "gold_chunk_id": r["chunk"]["chunk_id"],
            "gold_snippet": r["chunk"]["text"][:60],
            "expected_source": r["chunk"]["source"],
            "source_type": st,
            "desc_overlap": r["overlap"],
            "excluded": None,
        })

    p = Path("eval/questions_more.jsonl")
    p.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in out) + "\n", encoding="utf-8")
    import statistics
    ov = [x["desc_overlap"] for x in out]
    print(f"生成 {len(out)} 题 → {p}；按类型 {kept}")
    print(f"描述性重合：中位 {statistics.median(ov):.2f}  max {max(ov):.2f}")


if __name__ == "__main__":
    main()
