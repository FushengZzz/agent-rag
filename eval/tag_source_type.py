"""给 chunks 打 source_type / priority（P1）。

为什么按文件名前缀而不是让 LLM 分类：
  672 篇全部由本项目的抓取脚本命名，前缀与来源一一对应（deepseek-* / d2l-* / selfllm-* ...），
  规则可 100% 覆盖且可复现；用 LLM 打标既慢又不可重复，是过度设计。

五级（priority 越小越权威）：
  official 1  DeepSeek / FastAPI / sentence-transformers 官方文档与 README
  self     1  本项目自造的评测语料（data/raw，v1 组的答案来源）
  textbook 2  d2l / hello-algo / pumpkin-book / easy-rl / so-large-lm
  tutorial 3  self-llm 部署教程 / llm-cookbook
  note     4  llm_interview_note / rag-allin / llm-universe / prompt_engineering / vced

跑法：
    .venv/Scripts/python.exe -m eval.tag_source_type --chunks data/chunks_v5.jsonl
写入原文件（先备份为 .bak），保持行序与块数不变。
"""
from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

# 精确文件名优先于前缀：rag-faq.md 也以 "rag" 开头，但它不是 rag-allin
EXACT: dict[str, tuple[str, int]] = {
    "rag-faq.md": ("self", 1),
    "agent-patterns.md": ("self", 1),
    "fastapi.md": ("official", 1),
    "sentence-transformers.md": ("official", 1),
}

PREFIX: list[tuple[str, str, int]] = [
    ("deepseek-", "official", 1),
    ("fastapi-zh-", "official", 1),
    ("d2l-", "textbook", 2),
    ("helloalgo-", "textbook", 2),
    ("pumpkin-", "textbook", 2),
    ("easytl-", "textbook", 2),
    ("solargelm-", "textbook", 2),
    ("selfllm-", "tutorial", 3),
    ("cookbook-", "tutorial", 3),
    ("llmnote-", "note", 4),
    ("rag-allin-", "note", 4),
    ("llmuni-", "note", 4),
    ("prompteng-", "note", 4),
    ("vced-", "note", 4),
]


def classify(source: str) -> tuple[str, int] | None:
    if source in EXACT:
        return EXACT[source]
    for prefix, stype, prio in PREFIX:
        if source.startswith(prefix):
            return stype, prio
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", default="data/chunks_v5.jsonl")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    p = Path(args.chunks)
    rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    first_id, last_id = rows[0]["chunk_id"], rows[-1]["chunk_id"]

    unmatched: list[str] = []
    by_type = Counter()
    for r in rows:
        got = classify(r["source"])
        if got is None:
            unmatched.append(r["source"])
            continue
        r["source_type"], r["priority"] = got
        by_type[got[0]] += 1

    print(f"块数 {len(rows)}；已打标 {len(rows) - len(unmatched)} ({100*(len(rows)-len(unmatched))/len(rows):.1f}%)")
    print("按类型块数:", dict(by_type.most_common()))
    if unmatched:
        print("未匹配（必须为 0）:", sorted(set(unmatched))[:10])

    if args.dry_run:
        print("dry-run，不写盘")
        return

    shutil.copy2(p, p.with_suffix(p.suffix + ".bak"))
    p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    # 写盘后自检：行序与块数不能变（索引是按行号对应的）
    check = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(check) == len(rows), "写盘后块数变了"
    assert check[0]["chunk_id"] == first_id and check[-1]["chunk_id"] == last_id, "写盘后行序变了"
    print(f"写盘完成（备份 {p.name}.bak），首/末块 {first_id} / {last_id} 未变")


if __name__ == "__main__":
    main()
