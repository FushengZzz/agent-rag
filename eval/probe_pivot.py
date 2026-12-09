"""模型会不会自己发起"限定来源"：不给文件名，先全局搜，再决定是否收窄到某一篇。

arm base : 现状工具描述
arm hint : 描述里明确鼓励"结果集中在某篇时可传 source 再查"

输出：正确率、pivot 率（有 search_docs 带 source 的行）、平均检索次数。

跑法：
    AGENT_INDEX=data/index_v7.npz ... --arm base --out eval/pv_base.json
    AGENT_INDEX=data/index_v7.npz ... --arm hint --out eval/pv_hint.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import app.agent as agent
from app import memory

QS = [
    dict(id="P1", q="Qwen3-8B-LoRA 教程固定的 transformers 版本是多少？", keys=["4.51.3"]),
    dict(id="P2", q="Atom-7B-chat 全量微调脚本用什么命令启动训练？", keys=["deepspeed --num_gpus"]),
    dict(id="P3", q="Milvus 的 pk 字段用什么数据类型？", keys=["VARCHAR"]),
    dict(id="P4", q="Switch-Base+ 比 Switch-Base 少用多少步？", keys=["780"]),
]
HINT = ("在本地知识库里做语义检索，返回最相关的若干文本块及其来源。"
        "先做全局检索；如果结果集中在某一篇文档、或需要在该文档内继续找更精确的段落，"
        "可以把该来源文件名传给 source 再查一次（只在该文档内检索）。"
        "凡是涉及'文档里怎么说的''某个概念的定义/做法'都要用它。不要用它做数学计算。")


def norm(s: str) -> str:
    return "".join((s or "").split()).replace("**", "")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["base", "hint"], required=True)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    if a.arm == "hint":
        schemas = []
        for t in agent.TOOL_SCHEMAS:
            t = json.loads(json.dumps(t))
            if t["function"]["name"] == "search_docs":
                t["function"]["description"] = HINT
            schemas.append(t)
        agent.TOOL_SCHEMAS = schemas

    rows = []
    for q in QS:
        for i in range(a.repeat):
            sid = f"pv-{a.arm}-{q['id']}-{i}-{int(time.time())}"
            memory.reset(sid)
            t0 = time.perf_counter()
            r = agent.run_agent(q["q"], memory.get_context(sid))
            calls = [s.get("args") or {} for s in r["steps"] if s.get("tool") == "search_docs"]
            ans = r.get("answer") or ""
            rows.append({
                "id": q["id"], "rep": i,
                "ok": all(norm(k) in norm(ans) for k in q["keys"]),
                "pivot": any(c.get("source") for c in calls),
                "searches": len(calls),
                "args": calls,
                "ms": round((time.perf_counter() - t0) * 1000),
                "answer": ans,
            })
    k = sum(r["ok"] for r in rows); p = sum(r["pivot"] for r in rows)
    print(f"[{a.arm}] 正确 {k}/{len(rows)} = {100*k/len(rows):.0f}%  "
          f"pivot {p}/{len(rows)} = {100*p/len(rows):.0f}%  "
          f"均检索 {sum(r['searches'] for r in rows)/len(rows):.2f}")
    Path(a.out).write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
