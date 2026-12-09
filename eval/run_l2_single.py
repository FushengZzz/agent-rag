"""单次检索 + 一次生成（无 Agent 循环）的对照臂。

目的：量化「Agent 的多轮检索/改写」相对「单次检索 + 一次生成」到底值多少。
两臂共用：同一检索配置（RRF+先验+条件精排）、同一 LLM、同一 system prompt 精神、同一判定。

跑法（与 Agent 臂同环境变量）：
    AGENT_RETRIEVAL=rrf AGENT_PRIOR=0.08 AGENT_RERANK=threshold AGENT_RERANK_THRESHOLD=0.75 \
    python -m eval.run_l2_single --questions eval/questions_l2_hard.jsonl --repeat 3 --out eval/l2_single.json
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

from app.llm import MODEL, get_client
from app.tools.registry import search_docs

SYSTEM = (
    "你是文档问答助手。只能依据用户提供的资料回答。"
    "资料里找不到依据时，直接说「文档里没有找到相关依据」，不要凭常识补充。"
    "回答简洁（不超过 200 字），并在句末标注来源文件名。"
)


def norm(s: str) -> str:
    return "".join((s or "").split()).replace("**", "")


def keys_hit(q: dict, answer: str) -> bool:
    t = norm(answer)
    if q.get("keys_all"):
        return all(norm(k) in t for k in q["keys_all"])
    return any(norm(k) in t for k in q.get("keys", []))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default="eval/questions_l2_hard.jsonl")
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--out", default="eval/l2_single.json")
    a = ap.parse_args()

    qs = [json.loads(l) for l in Path(a.questions).read_text(encoding="utf-8").splitlines() if l.strip()]
    client = get_client()
    rows = []
    t0 = time.perf_counter()
    for q in qs:
        for i in range(a.repeat):
            st = time.perf_counter()
            tool = search_docs(q["question"], 5)          # 只检索一次、无改写、无多轮
            user = f"资料：\n{tool.content}\n\n问题：{q['question']}\n\n请依据资料回答。"
            answer, err = "", None
            for attempt in range(3):                      # 429 退避，否则会被计成答错
                try:
                    resp = client.chat.completions.create(
                        model=MODEL,
                        messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
                        max_tokens=400,
                    )
                    answer = resp.choices[0].message.content or ""
                    break
                except Exception as e:
                    err = type(e).__name__
                    time.sleep(15 * (attempt + 1))
            actual = {s.get("source", "") for s in tool.sources}
            cited = set(re.findall(r"[A-Za-z0-9_.\-]+\.md", answer))
            rows.append({
                "id": q["id"], "rep": i, "group": q.get("group", "hard"),
                "answer_ok": keys_hit(q, answer),
                "cited": bool(cited) or bool(re.search(r"\[\d+\]", answer)),
                "hallucinated_citation": any(not any(a == c or a.endswith(c) for a in actual) for c in cited),
                "grounded": all(e in actual for e in (q.get("expected_sources") or [q["expected_source"]])),
                "steps": 1,
                "ctx_chars": len(tool.content),
                "elapsed_ms": round((time.perf_counter() - st) * 1000, 1),
                "error": err,
                "sources": sorted(actual),
                "answer": answer,
            })

    n = len(rows)
    ok = sum(1 for r in rows if r["answer_ok"])
    grounded = sum(1 for r in rows if r["answer_ok"] and r["grounded"])
    print(f"[single] n={n} 答案命中 {ok}/{n}={100*ok/n:.1f}%  答对且有依据 {grounded}/{n}={100*grounded/n:.1f}%  "
          f"虚构引用 {sum(1 for r in rows if r['hallucinated_citation'])}  "
          f"error {sum(1 for r in rows if r['error'])}  "
          f"平均耗时 {sum(r['elapsed_ms'] for r in rows)/n:.0f}ms  wall={time.perf_counter()-t0:.0f}s")
    Path(a.out).write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    Path(a.out).with_suffix(".rows.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
