"""真实失败题上的 pivot 对照：6 题（gold 文档曾出现但答错）。

其中 H14/H18/H33 的 gold 块只在"文档内检索"里进 top-5，全局拿不到；
H16/H20/H44 是 gold 已经在全局 top-5 却仍答错（生成问题，pivot 预计无效）。

跑法：
    ... --arm base --out eval/pv2_base.json
    ... --arm hint --out eval/pv2_hint.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import app.agent as agent
from app import memory

QS = [
    dict(id="H14", q="MiniMax-M2 用 SGLang 启动时怎么指定张量并行和专家并行？", keys=["--tp-size 8"]),
    dict(id="H16", q="GQA 是哪一年、由谁提出的？", keys=["2023"]),
    dict(id="H18", q="FastAPI 报错响应里的 detail 字段长什么样？", keys=["Item not found"]),
    dict(id="H20", q="PowerShell 里怎么给 FastAPI 设置环境变量？", keys=["$Env:ADMIN_EMAIL"]),
    dict(id="H33", q="Qwen3-VL-4B-Instruct 的 LoRA 微调脚本里，lora_dropout 是从哪里取值的？", keys=["lora_config_dict"]),
    dict(id="H44", q="QLoRA 首次做到了什么？", keys=["780 GB"]),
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
            sid = f"pv2-{a.arm}-{q['id']}-{i}-{int(time.time())}"
            memory.reset(sid)
            r = agent.run_agent(q["q"], memory.get_context(sid))
            calls = [s.get("args") or {} for s in r["steps"] if s.get("tool") == "search_docs"]
            ans = r.get("answer") or ""
            rows.append({
                "id": q["id"], "rep": i,
                "ok": all(norm(k) in norm(ans) for k in q["keys"]),
                "pivot": any(c.get("source") for c in calls),
                "searches": len(calls),
                "answer": ans,
            })
    by = {}
    for r in rows:
        by.setdefault(r["id"], [0, 0, 0])
        by[r["id"]][0] += r["ok"]; by[r["id"]][1] += r["pivot"]; by[r["id"]][2] += 1
    k = sum(r["ok"] for r in rows)
    print(f"[{a.arm}] 正确 {k}/{len(rows)} = {100*k/len(rows):.0f}%  "
          f"pivot {sum(r['pivot'] for r in rows)}/{len(rows)}")
    for qid, (ok, pv, n) in by.items():
        print(f"  {qid}: ok {ok}/{n}  pivot {pv}/{n}")
    Path(a.out).write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
