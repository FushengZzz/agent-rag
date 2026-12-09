"""用当前题集的 keys 重算 rows 文件里的 answer_ok（不改答案、不重跑）。

用途：判据本身写错（语言不匹配 / 锚点选错）时，修正后对所有臂统一重算，
避免"改判据等于改结论"。答案文本都在 rows 里，重算可复现。

跑法：
    .venv/Scripts/python.exe -m eval.rescore eval/l2_single47.json eval/questions_l2_hard47.jsonl
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def norm(s: str) -> str:
    return "".join((s or "").split()).replace("**", "")


def keys_hit(q: dict, answer: str) -> bool:
    t = norm(answer)
    if q.get("keys_all"):
        return all(norm(k) in t for k in q["keys_all"])
    return any(norm(k) in t for k in q.get("keys", []))


def main() -> None:
    rows_path, q_path = Path(sys.argv[1]), Path(sys.argv[2])
    qs = {q["id"]: q for q in
          (json.loads(l) for l in q_path.read_text(encoding="utf-8").splitlines() if l.strip())}
    rows = json.loads(rows_path.read_text(encoding="utf-8"))
    before = sum(1 for r in rows if r["answer_ok"])
    for r in rows:
        r["answer_ok"] = keys_hit(qs[r["id"]], r.get("answer", ""))
    after = sum(1 for r in rows if r["answer_ok"])
    rows_path.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{rows_path}: {before}/{len(rows)} -> {after}/{len(rows)}")


if __name__ == "__main__":
    main()
