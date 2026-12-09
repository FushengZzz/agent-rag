"""对 H16/H18/H20/H44 做逐题现场诊断：gold 原文、全局 top-5、每步检索参数、最终答案。

跑法：
    AGENT_INDEX=data/index_v7.npz ... .venv/Scripts/python.exe -m eval.diag_four
"""
from __future__ import annotations

import json
from pathlib import Path

from app.agent import run_agent
from app.tools.registry import search_docs
from eval.golds import load_gold_texts, norm

IDS = ["H16", "H18", "H20", "H44"]
QS = {q["id"]: q for q in
      (json.loads(l) for l in Path("eval/questions_l2_hard47.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())}
GT = load_gold_texts("data/chunks_v7.jsonl")
CH = {}
for line in Path("data/chunks_v7.jsonl").read_text(encoding="utf-8").splitlines():
    r = json.loads(line)
    CH[r["chunk_id"]] = r["text"]


def main() -> None:
    for qid in IDS:
        q = QS[qid]
        print("=" * 90)
        print(f"{qid}: {q['question']}   keys={q['keys']}")
        gid = q["gold_chunk_id"]
        print(f"gold={gid}  长度={len(CH.get(gid,''))}")
        print("gold 原文：", CH.get(gid, "（不在 v7）")[:300].replace("\n", " "))
        g = search_docs(q["question"], 5)
        print("全局 top-5：")
        for s in g.sources:
            mark = " <== gold块" if s["chunk_id"] == gid else ""
            print(f"   {s['chunk_id']}  score={s['score']:.3f}{mark}")
        for i in range(2):
            r = run_agent(q["question"], [])
            print(f"-- run{i+1} 步数={len(r['steps'])} sources={[s['chunk_id'] for s in r['sources']]}")
            for st in r["steps"]:
                if st.get("tool"):
                    print(f"     TOOL {st['tool']} args={st.get('args')} result={st.get('result','')[:90].replace(chr(10),' ')}")
            print("   answer:", r["answer"][:220].replace("\n", " "))


if __name__ == "__main__":
    main()
