"""47 题 prompt A/B：基线 system prompt vs "第一次检索只做最小改写"。

跑法：
    AGENT_INDEX=data/index_v7.npz ... --arm base    --out eval/pr_base.json
    AGENT_INDEX=data/index_v7.npz ... --arm minimal --out eval/pr_min.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import app.agent as agent
from app import memory

QS = Path("eval/questions_l2_hard47.jsonl")
MIN_RULE = (
    "1. 先判断是否需要查资料。涉及文档内容的问题，必须先调用 search_docs。\n"
    "   第一次检索只做最小改写：仅把口语化、指代不清的部分（如'它''那篇''这个'）换成具体对象；\n"
    "   问题里已有核心实体（型号、参数名、文档名）就直接用，不要扩写全称、不要加同义解释。\n"
    "   后续检索可以自由换说法。"
)
FEWSHOT_RULE = (
    "1. 先判断是否需要查资料。涉及文档内容的问题，必须先调用 search_docs。\n"
    "   第一次检索的 query 只做最小改写：口语化或指代不清时才替换主语；核心实体已在问句里就原样保留。\n"
    "   例：\n"
    "     输入：RRF 原理是什么？\n"
    "     输出：RRF 的原理\n"
    "     不要输出：RRF 排序融合的原理\n"
    "     输入：它有哪些限制？\n"
    "     输出：图像理解接口有哪些限制\n"
    "   这条限制只针对第一次检索；之后的检索可以自由换说法、扩写或拆解。"
)
OLD_RULE = "1. 先判断是否需要查资料。涉及文档内容的问题，必须先调用 search_docs。"


def norm(s: str) -> str:
    return "".join((s or "").split()).replace("**", "")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["base", "minimal", "fewshot", "current"], required=True)
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.arm == "current":
        pass  # 用文件里当前的 SYSTEM_PROMPT（用户手改版）
    elif a.arm in ("minimal", "fewshot"):
        assert OLD_RULE in agent.SYSTEM_PROMPT
        agent.SYSTEM_PROMPT = agent.SYSTEM_PROMPT.replace(
            OLD_RULE, MIN_RULE if a.arm == "minimal" else FEWSHOT_RULE)

    qs = [json.loads(l) for l in QS.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = []
    for q in qs:
        for i in range(a.repeat):
            sid = f"pr-{a.arm}-{q['id']}-{i}-{int(time.time())}"
            memory.reset(sid)
            r = agent.run_agent(q["question"], memory.get_context(sid))
            ans = r.get("answer") or ""
            t = norm(ans)
            if q.get("keys_all"):
                ok = all(norm(k) in t for k in q["keys_all"])
            else:
                ok = any(norm(k) in t for k in q["keys"])
            rows.append({
                "id": q["id"], "rep": i, "ok": ok,
                "searches": sum(1 for s in r["steps"] if s.get("tool") == "search_docs"),
                "first_query": next((s.get("args", {}).get("query") for s in r["steps"] if s.get("tool") == "search_docs"), None),
                "answer": ans,
            })
    k = sum(r["ok"] for r in rows)
    print(f"[{a.arm}] {k}/{len(rows)} = {100*k/len(rows):.1f}%")
    Path(a.out).write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
