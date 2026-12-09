"""清洗前后检索对比：47 题 gold 是否进 top-5（走产品入口，含门控/精排）。

跑法（两个进程，各读一个索引）：
    AGENT_INDEX=data/index_v6.npz ... python -m eval.check_clean
    AGENT_INDEX=data/index_v7.npz ... python -m eval.check_clean
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from app.tools.registry import search_docs
from eval.golds import load_gold_texts, norm

Q = Path("eval/questions_l2_hard47.jsonl")


def main() -> None:
    qs = [json.loads(l) for l in Q.read_text(encoding="utf-8").splitlines() if l.strip()]
    gt = load_gold_texts("data/chunks_v7.jsonl" if "v7" in __import__("os").getenv("AGENT_INDEX", "") else "data/chunks_v6.jsonl")
    ok = 0
    ms = []
    for q in qs:
        t = time.perf_counter()
        r = search_docs(q["question"], 5)
        ms.append((time.perf_counter() - t) * 1000)
        text = norm(r.content)
        if norm(gt[q["gold_chunk_id"]]) in text:
            ok += 1
    print(f"{__import__('os').getenv('AGENT_INDEX')}: gold@5 {ok}/{len(qs)} = {100*ok/len(qs):.1f}%  "
          f"均耗时 {sum(ms)/len(ms):.0f}ms")


if __name__ == "__main__":
    main()
