"""L2 单臂 runner：在当前的 AGENT_EXPAND* 环境变量下跑一遍端到端评测。

为什么单独拆一个文件：`registry.py` 在 **import 时**读 `os.getenv("AGENT_EXPAND")`。
同一个进程里改环境变量不会生效，而且模型/索引都会复用、状态不干净。
所以"一个进程只跑一个配置"，由 `eval/compare_expand.py` 用 subprocess 编排。

跑法（一般不直接调，由 compare_expand.py 起）：
    AGENT_EXPAND=neighbor AGENT_EXPAND_WINDOW=2 AGENT_EXPAND_MAX_CHARS=3000 \
      python -m eval.run_l2_arm --out eval/l2_neighbor.json
"""

import argparse
import json
import os
import time
from pathlib import Path

from eval.run_eval import eval_end_to_end, load_questions


def summarizing(rows: list[dict]) -> dict:
    """把 eval_end_to_end 的逐题结果汇总成一行指标。

    rows 每项形如：
        {"id","group","answer_ok","cited","hallucinated_citation",
         "steps","ctx_chars","elapsed_ms","answer"}

    7 个数：
      n               题数（含 repeat 的每一轮）
      answer_ok       answer_ok 的题数（绝对值，便于和 rate 对照）
      answer_ok_rate  answer_ok / n
      halluc          虚构引用数（**必须单独报，这是 small-to-big 的主要风险**）
      cited_rate      带引用比例
      avg_steps       平均步数
      avg_ctx_chars   平均每题的检索上下文总字符（来自 agent.py 的 result_chars）
      avg_ms          平均单题耗时（run_eval 里按题计时）

    分母一律用 n（含重复轮次）：repeat=2 时同一题算两次，指标是"调用级"而不是"题级"。
    """
    n = len(rows)
    if n == 0:
        return {"n": 0, "answer_ok": 0, "answer_ok_rate": 0.0, "halluc": 0,
                "cited_rate": 0.0, "avg_steps": 0.0, "avg_ctx_chars": 0, "avg_ms": 0}

    ok = sum(1 for r in rows if r.get("answer_ok"))
    cited = sum(1 for r in rows if r.get("cited"))
    halluc = sum(1 for r in rows if r.get("hallucinated_citation"))

    return {
        "n": n,
        "answer_ok": ok,
        "answer_ok_rate": round(ok / n, 4),
        "halluc": halluc,
        "cited_rate": round(cited / n, 4),
        "avg_steps": round(sum(r.get("steps", 0) for r in rows) / n, 2),
        "avg_ctx_chars": round(sum(r.get("ctx_chars", 0) for r in rows) / n),
        "avg_ms": round(sum(r.get("elapsed_ms", 0) for r in rows) / n),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--out", required=True)
    ap.add_argument("--questions", default=None,
                    help="题库路径；默认用 run_eval.load_questions() 的默认集（82 题，其中 synth 不可判分）")
    args = ap.parse_args()

    arm = {
        "expand": os.getenv("AGENT_EXPAND", "none"),
        "window": int(os.getenv("AGENT_EXPAND_WINDOW", "1")),
        "cap": int(os.getenv("AGENT_EXPAND_MAX_CHARS", "2000")),
        "index": os.getenv("AGENT_INDEX", "data/index.npz"),
    }
    print(f"[arm] {arm}   repeat={args.repeat}")

    qs = load_questions([Path(args.questions)]) if args.questions else load_questions()
    print(f"[arm] 题数 {len(qs)}，预计调用 {len(qs) * args.repeat} 次")

    t0 = time.perf_counter()
    rows = eval_end_to_end(qs, args.repeat)
    elapsed = time.perf_counter() - t0

    # 逐题明细落盘：只存汇总的话，出了问题无法归因（本轮 A/B 就吃过这个亏）
    rows_out = Path(args.out).with_suffix(".rows.json")
    rows_out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")

    result = summarizing(rows)
    result.update(arm)
    result["wall_seconds"] = round(elapsed, 1)

    Path(args.out).write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


# ---------------------------------------------------------------------------
# 需要配合的两处埋点（各 1 行，否则 avg_ctx_chars 算不出来）
# ---------------------------------------------------------------------------
# 1) app/agent.py 里 append step 时补一个字段：
#       steps.append({"tool": tc.function.name, "args": args,
#                     "result": result.content[:200],
#                     "result_chars": len(result.content)})      # ← 新增
#
# 2) 若同时在跑 review/引用校验，注意 sources 只应来自命中块（context.py 已断言）。
#
# 为什么用 result_chars 而不是在 context.py 里加全局计数器：
#   计数器是跨线程共享的可变状态，和之前 cache 那个坑同类；steps 是每题独立的，
#   天然按题归因，也不会在并发下串味。


if __name__ == "__main__":
    main()
