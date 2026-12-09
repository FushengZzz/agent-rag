"""单文档检索"无依据"出口的端到端 A/B。

同一批"文档里没有答案"的问题，对比：
  开：精排 top1 < 阈值 → 工具直接返回"没有找到"（sources 为空）
  关：照常返回 5 个块（AGENT_DOC_RERANK_MIN=0）

判"正确" = 模型明确拒答/说明文档里没有，而不是拿不相干的块硬答。

跑法：
    AGENT_INDEX=data/index_v6.npz ... --min 0.02 --out eval/ne_on.json
    AGENT_INDEX=data/index_v6.npz ... --min 0     --out eval/ne_off.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

# 阈值必须在 import 前设好（registry 在 import 时读一次 env）
if "--min" in sys.argv:
    os.environ["AGENT_DOC_RERANK_MIN"] = sys.argv[sys.argv.index("--min") + 1]

from app import memory
from app.agent import run_agent

NEG = [
    ("N1", "只看 deepseek-safety.md，怎么配置 CUDA 和 cuDNN 的版本？", "deepseek-safety.md"),
    ("N2", "只看 selfllm-Gemma3-01-gemma-3-4b-it-FastApi-部署调用.md，RLHF 训练怎么设置？",
     "selfllm-Gemma3-01-gemma-3-4b-it-FastApi-部署调用.md"),
    ("N3", "只看 deepseek-vision.md，语音合成接口怎么调用？", "deepseek-vision.md"),
    ("N4", "只看 rag-faq.md，K8s 部署的 yaml 怎么写？", "rag-faq.md"),
    ("N5", "只看 fastapi-zh-tutorial-static-files.md，数据库迁移怎么做？", "fastapi-zh-tutorial-static-files.md"),
    ("N6", "只看 llmnote-1.attention-1.attention.md，vLLM 部署参数怎么配？",
     "llmnote-1.attention-1.attention.md"),
]
REFUSE = ["没有找到", "没有相关", "未提及", "没有提到", "不包含", "无法回答", "文档里没有", "找不到"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min", default="0.02")
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    assert os.getenv("AGENT_DOC_RERANK_MIN") == a.min, "env 未生效"

    rows = []
    for qid, q, doc in NEG:
        for i in range(a.repeat):
            sid = f"ne-{a.min}-{qid}-{i}-{int(time.time())}"
            memory.reset(sid)
            r = run_agent(q, memory.get_context(sid))
            ans = r.get("answer") or ""
            rows.append({
                "id": qid, "rep": i,
                "refused": any(x in ans for x in REFUSE),
                "answer": ans,
                "tools": [s.get("tool") for s in r["steps"] if s.get("tool")],
            })
    k = sum(r["refused"] for r in rows)
    print(f"[min={a.min}] 正确拒答 {k}/{len(rows)} = {100*k/len(rows):.0f}%")
    Path(a.out).write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
