"""分层题集：gold 落在 tutorial / note 里的 20 题（回答"filter 是否有害"）。

为什么必须单独一套：
  现有 72 道合成题的 gold **100% 在 official/self**（题目就是从官方文档块生成的），
  在这套题上做 filter 相当于"把答案所在的 5% 留下"——数字必然好看，说明不了 filter 的真实影响。
  只有让 gold 落在 tutorial/note，才能看出"按 source_type 过滤"会不会把该答的问题也过滤掉。

做法：
  从 v6 里各抽 10 个 tutorial / note 块（长度 200–600 字符，避开模板化段落），
  用 gen_questions.GEN_PROMPT 生成问题，过滤烂题，落 eval/questions_strat.jsonl。

跑法：
    .venv/Scripts/python.exe -m eval.gen_strat
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

from eval.gen_questions import gen_one, is_bad_question

WANT = {"tutorial": 10, "note": 10}
SEED = 11


def main() -> None:
    rows = [json.loads(l) for l in Path("data/chunks_v6.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    random.seed(SEED)

    pool: dict[str, list[dict]] = {}
    for r in rows:
        st = r.get("source_type")
        if st in WANT and 200 <= len(r["text"]) <= 600:
            # 避开导航/模板痕迹重的块
            if re.search(r"(README|目录|下载|安装依赖|pip install|git clone)", r["text"][:120]):
                continue
            pool.setdefault(st, []).append(r)

    out = []
    for st, n in WANT.items():
        cands = pool.get(st, [])
        random.shuffle(cands)
        got = 0
        for r in cands:
            if got >= n:
                break
            try:
                q = gen_one(r["text"])
            except Exception as e:
                print("  生成失败:", type(e).__name__)
                continue
            if is_bad_question(q, r["text"]):
                continue
            out.append({
                "id": f"ST{len(out)+1:02d}",
                "group": "strat",
                "question": q,
                "gold_chunk_id": r["chunk_id"],
                "gold_snippet": r["text"][:60],
                "expected_source": r["source"],
                "source_type": st,
                "excluded": None,
            })
            got += 1
        print(f"{st}: 生成 {got}/{n}")

    p = Path("eval/questions_strat.jsonl")
    p.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in out) + "\n", encoding="utf-8")
    from collections import Counter
    print(f"共 {len(out)} 题 → {p}；类型分布 {dict(Counter(x['source_type'] for x in out))}")


if __name__ == "__main__":
    main()
