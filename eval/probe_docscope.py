"""文档内题集 + 端到端 A/B（source 参数开 vs 关）。

题目都写成"只看 <文件>：<问题>"，答案是该文档里与模板同类文档**不同**的取值，
所以不限定时容易被别的教程带偏。

  arm on  : schema 带 source 参数（现状）
  arm off : 从 TOOL_SCHEMAS 里删掉 source 属性（模型无法限定文档）

判分：keys（或 keys_all）命中；负例题判"是否拒答"。

跑法：
    AGENT_INDEX=data/index_v7.npz ... --arm on  --out eval/ds_on.json
    AGENT_INDEX=data/index_v7.npz ... --arm off --out eval/ds_off.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import app.agent as agent
from app import memory

QS = [
    dict(id="D1", q="只看 selfllm-Qwen3-05-Qwen3-8B-LoRA及SwanLab可视化记录.md：它固定的 transformers 版本是多少？",
         doc="selfllm-Qwen3-05-Qwen3-8B-LoRA及SwanLab可视化记录.md", keys=["4.51.3"]),
    dict(id="D2", q="只看 selfllm-Atom-04-Atom-7B-chat-全量微调.md：写好的训练脚本用什么命令启动？",
         doc="selfllm-Atom-04-Atom-7B-chat-全量微调.md", keys=["deepspeed --num_gpus"]),
    dict(id="D3", q="只看 selfllm-GLM-4.5-Air-03-GLM-4.5-Air-Lora-及-Swanlab-可视化微调.md：LoraConfig 里 lora_alpha 设成多少？",
         doc="selfllm-GLM-4.5-Air-03-GLM-4.5-Air-Lora-及-Swanlab-可视化微调.md", keys=["lora_alpha=32"]),
    dict(id="D4", q="只看 selfllm-MiniMax-M2-1-MiniMax-M2-Blog.md：MiniMaxM2MLP 的隐藏维度字段叫什么？",
         doc="selfllm-MiniMax-M2-1-MiniMax-M2-Blog.md", keys=["ffn_dim"]),
    dict(id="D5", q="只看 rag-allin-chapter4-13_text2sql.md：Milvus 的 pk 字段用什么数据类型？",
         doc="rag-allin-chapter4-13_text2sql.md", keys=["VARCHAR"]),
    dict(id="D6", q="只看 selfllm-MiniMax-M2-4-MiniMax-M2-EvalScope.md：AIME2025 聚焦哪些数学主题？",
         doc="selfllm-MiniMax-M2-4-MiniMax-M2-EvalScope.md", keys=["数论", "组合"]),
    dict(id="D7", q="只看 llmnote-3.LLM-MoE-Switch-Transformers-3.LLM-MoE-Switch-Transformers.md：Switch-Base+ 用了多少步？",
         doc="llmnote-3.LLM-MoE-Switch-Transformers-3.LLM-MoE-Switch-Transformers.md", keys=["780"]),
    dict(id="D8", q="只看 llmnote-2.jieba分词用法及原理-2.jieba分词用法及原理.md：搜索引擎模式的函数名是什么？",
         doc="llmnote-2.jieba分词用法及原理-2.jieba分词用法及原理.md", keys=["cut_for_search"]),
    dict(id="N1", q="只看 deepseek-safety.md：怎么配置 CUDA 和 cuDNN 的版本？",
         doc="deepseek-safety.md", refuse=True),
    dict(id="N2", q="只看 rag-faq.md：K8s 部署的 yaml 怎么写？", doc="rag-faq.md", refuse=True),
    dict(id="N3", q="只看 deepseek-vision.md：语音合成接口怎么调用？", doc="deepseek-vision.md", refuse=True),
]
REFUSE = ["没有找到", "没有相关", "未提及", "没有提到", "不包含", "无法回答", "文档里没有", "找不到", "检索不到"]


def norm(s: str) -> str:
    return "".join((s or "").split()).replace("**", "")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["on", "off"], required=True)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    if a.arm == "off":
        schemas = []
        for t in agent.TOOL_SCHEMAS:
            t = json.loads(json.dumps(t))
            if t["function"]["name"] == "search_docs":
                t["function"]["parameters"]["properties"].pop("source", None)
            schemas.append(t)
        agent.TOOL_SCHEMAS = schemas

    rows = []
    for q in QS:
        for i in range(a.repeat):
            sid = f"ds-{a.arm}-{q['id']}-{i}-{int(time.time())}"
            memory.reset(sid)
            t0 = time.perf_counter()
            r = agent.run_agent(q["q"], memory.get_context(sid))
            ans = r.get("answer") or ""
            if q.get("refuse"):
                ok = any(x in ans for x in REFUSE)
            else:
                t = norm(ans)
                ok = all(norm(k) in t for k in q.get("keys_all") or q["keys"])
            rows.append({
                "id": q["id"], "rep": i, "ok": ok,
                "searches": sum(1 for s in r["steps"] if s.get("tool") == "search_docs"),
                "args": [s.get("args") for s in r["steps"] if s.get("tool") == "search_docs"],
                "ms": round((time.perf_counter() - t0) * 1000),
                "answer": ans,
            })
    k = sum(r["ok"] for r in rows)
    print(f"[{a.arm}] 正确 {k}/{len(rows)} = {100*k/len(rows):.0f}%  "
          f"均检索 {sum(r['searches'] for r in rows)/len(rows):.2f} 次  "
          f"均耗时 {sum(r['ms'] for r in rows)/len(rows):.0f}ms")
    Path(a.out).write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
