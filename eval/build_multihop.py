"""构建"跨文档"题：答案必须同时用到两个不同文档里的两个事实。

有效性的硬条件（脚本逐条断言）：
  1. 两个 key 分别出现在各自的 gold 块里；
  2. 两个 gold 块来自不同文档；
  3. **单次检索（原句 top-5）拿不到两个事实**——否则单次臂也能答，题目无效。

判分用 keys_all（两个事实都出现才算对）。

跑法：
    AGENT_INDEX=data/index_v6.npz AGENT_RETRIEVAL=rrf AGENT_RERANK=threshold \
    AGENT_PRIOR=0.08 .venv/Scripts/python.exe -m eval.build_multihop
"""
from __future__ import annotations

import json
from pathlib import Path

from app.tools.registry import search_docs
from eval.golds import load_gold_texts, norm

ITEMS = [
    dict(id="MH01",
         q="LLaMA 65B 做 16bit 全量微调需要多大显存？Gemma-2B 的 LangChain 示例又推荐什么显卡？",
         gold=["llmnote-4.lora-4.lora.md#9",
               "selfllm-Gemma-02-Gemma-2B-Instruct-langchain-接入.md#0"],
         keys=["780 GB", "3090"]),
    dict(id="MH02",
         q="Atom-7B-chat 和 Qwen-7B-chat 的全量微调脚本里，--output_dir 分别指向哪个目录？",
         gold=["selfllm-Atom-04-Atom-7B-chat-全量微调.md#5",
               "selfllm-Qwen-06-Qwen-7B-chat-全量微调.md#5"],
         keys=["./output/Atom", "./output/Qwen"]),
    dict(id="MH03",
         q="Qwen3-8B-LoRA 教程和 InternLM-Chat-7B 的 FastAPI 教程，各自固定了哪个 transformers 版本？",
         gold=["selfllm-Qwen3-05-Qwen3-8B-LoRA及SwanLab可视化记录.md#0",
               "selfllm-InternLM-02-internLM-Chat-7B-FastApi.md#1"],
         keys=["4.51.3", "4.35.2"]),
    dict(id="MH04",
         q="FastAPI 从哪个版本开始支持 Annotated？InternLM 的部署教程把 FastAPI 固定在哪个版本？",
         gold=["fastapi-zh-tutorial-query-params-str-validations.md#1",
               "selfllm-InternLM-02-internLM-Chat-7B-FastApi.md#1"],
         keys=["0.95.0", "0.104.1"]),
    # 复合问句版：两个事实领域相距很远，单次检索通常只覆盖一个
    dict(id="MH05",
         q="DeepSeek 的 logprobs 参数最大能设到多少？jieba 的搜索引擎模式用哪个函数？",
         gold=["deepseek-api-create-completion.md#4",
               "llmnote-2.jieba分词用法及原理-2.jieba分词用法及原理.md#8"],
         keys=["20", "cut_for_search"]),
    dict(id="MH07",
         q="Milvus 集合的 pk 字段用什么类型？FastAPI 的 StaticFiles 从哪个包导入？",
         gold=["rag-allin-chapter4-13_text2sql.md#8",
               "fastapi-zh-tutorial-static-files.md#1"],
         keys=["VARCHAR", "starlette.staticfiles"]),
    dict(id="MH06",
         q="InternLM 的 FastAPI 教程固定的 uvicorn 版本，和 Yi-6B 接入 LangChain 时固定的 langchain 版本，分别是多少？",
         gold=["selfllm-InternLM-02-internLM-Chat-7B-FastApi.md#1",
               "selfllm-Yi-02-Yi-6B-Chat-接入langchain搭建知识库助手.md#2"],
         keys=["0.24.0.post1", "0.0.292"]),
]


def main() -> None:
    gt = load_gold_texts("data/chunks_v6.jsonl")
    out = []
    for it in ITEMS:
        for gid, key in zip(it["gold"], it["keys"]):
            assert gid in gt, f"{it['id']} gold 块不存在: {gid}"
            assert norm(key) in gt[gid], f"{it['id']} key {key!r} 不在 {gid}"
        docs = {g.split(".md#")[0] for g in it["gold"]}
        assert len(docs) == 2, f"{it['id']} 两个 gold 必须在不同文档: {docs}"
        # 单次检索（原句 top-5）是否已经包含两个事实
        tool = search_docs(it["q"], 5)
        blob = norm(tool.content)
        cover = [norm(k) in blob for k in it["keys"]]
        if all(cover):
            print(f"{it['id']} 单次 top-5 已覆盖两个事实 → 丢弃")
            continue
        out.append({
            "id": it["id"], "group": "multihop", "question": it["q"],
            "gold_chunk_ids": it["gold"],
            "expected_sources": [g.split(".md#")[0] + ".md" for g in it["gold"]],
            "keys_all": it["keys"],
            "single_shot_cover": cover,
            "note": "跨文档题：两个事实来自两篇文档，单次检索 top-5 覆盖不全",
        })
        print(f"{it['id']} 单次覆盖 {cover} 通过")
    Path("eval/questions_multihop.json").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in out) + "\n", encoding="utf-8")
    print(f"写出 {len(out)} 题 -> eval/questions_multihop.json")


if __name__ == "__main__":
    main()
