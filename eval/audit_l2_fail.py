"""人工审查辅助：把所有未命中的 L2 回答摊开，便于逐条判定。

输出每条：题号 / 问题 / keys / 检索到的来源 / 完整回答 / 自动提示（是否命中任一 key、是否"没找到"腔）
跑法：.venv/Scripts/python.exe -m eval.audit_l2_fail --arm eval/l2_new_main2.rows.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def norm(s: str) -> str:
    return "".join((s or "").split())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="eval/l2_new_main2.rows.json")
    ap.add_argument("--questions", default="eval/questions_l2_new.jsonl")
    args = ap.parse_args()

    qs = {q["id"]: q for q in (json.loads(l) for l in Path(args.questions).read_text(encoding="utf-8").splitlines() if l.strip())}
    rows = json.loads(Path(args.arm).read_text(encoding="utf-8"))
    fails = [r for r in rows if not r.get("answer_ok")]
    print(f"未命中 {len(fails)} 条（共 {len(rows)}）\n")

    seen = set()
    for r in fails:
        q = qs[r["id"]]
        keys = q.get("keys") or []
        ans = r.get("answer") or ""
        hit_keys = [k for k in keys if norm(k) in norm(ans)]
        not_found = any(x in ans for x in ("没有找到", "未找到", "没有直接", "未提及", "无法回答", "没有相关"))
        tag = "key疑似可命中" if hit_keys else ("模型称没找到" if not_found else "答案偏离")
        print("=" * 90)
        print(f"[{r['id']}] {q['question']}")
        print(f"  keys={keys}  →  {tag}")
        print(f"  来源: {r.get('sources')}")
        if r["id"] not in seen:
            seen.add(r["id"])
        print(f"  回答: {ans[:520].replace(chr(10), ' ')}")


if __name__ == "__main__":
    main()
