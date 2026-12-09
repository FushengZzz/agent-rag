"""条件重试的诊断跑分：带限流重试，并统计触发率/救回率。

为什么单独写：run_l2_arm 不处理 429，错误会被计成失败，污染对比。
这里对 terminated_by=error 做退避重试（最多 3 次），并记录每次重试提示是否触发。

跑法：
    AGENT_RETRY=1 AGENT_INDEX=... python -m eval.run_l2_retrydiag --repeat 2 --out eval/l2_retry_clean.json
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

from app import memory
from app.agent import chat

QUESTIONS = Path("eval/questions_l2_hard.jsonl")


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
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--out", default="eval/l2_retry_clean.json")
    a = ap.parse_args()

    qs = [json.loads(l) for l in Path(a.questions).read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = []
    for q in qs:
        for i in range(a.repeat):
            sid = f"retry-{q['id']}-{i}-{int(time.time())}"
            t0 = time.perf_counter()
            memory.reset(sid)
            result = None
            for attempt in range(3):
                r = chat(sid, q["question"])
                if r.get("terminated_by") != "error":
                    result = r
                    break
                memory.reset(sid)
                time.sleep(15 * (attempt + 1))
            if result is None:
                result = {"answer": "", "steps": [], "sources": [], "terminated_by": "error"}

            elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
            steps = result.get("steps") or []
            hints = [s for s in steps if isinstance(s, dict) and s.get("type") == "retry_hint"]
            searches = [s for s in steps if isinstance(s, dict) and s.get("tool") == "search_docs"]
            answer = result.get("answer") or ""
            actual = {s.get("source", "") for s in (result.get("sources") or [])}
            cited = set(re.findall(r"[A-Za-z0-9_.\-]+\.md", answer))
            rows.append({
                "id": q["id"], "rep": i, "group": q.get("group", "hard"),
                "answer_ok": keys_hit(q, answer),
                "triggered": len(hints) > 0,
                "searches": len(searches),
                "grounded": all(e in actual for e in (q.get("expected_sources") or [q["expected_source"]])),
                "hallucinated_citation": any(not any(a == c or a.endswith(c) for a in actual) for c in cited),
                "terminated_by": result.get("terminated_by"),
                "elapsed_ms": elapsed_ms,
                "answer": answer,
            })

    n = len(rows)
    ok = sum(1 for r in rows if r["answer_ok"])
    trig = sum(1 for r in rows if r["triggered"])
    err = sum(1 for r in rows if r["terminated_by"] == "error")
    print(f"[retry] n={n} 命中 {ok}/{n}={100*ok/n:.1f}%  触发重试 {trig}/{n}={100*trig/n:.0f}%  "
          f"平均检索 {sum(r['searches'] for r in rows)/n:.2f} 次  均耗时 {sum(r['elapsed_ms'] for r in rows)/n:.0f}ms  error {err}")
    Path(a.out).write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
