"""L2 开/关对照编排：两组各起一个子进程，跑完拼成一张表。

为什么用 subprocess 而不是同进程跑两组：
  registry.py 在 import 时读 AGENT_EXPAND，进程内改环境变量不生效；
  同进程还会复用已加载的模型和缓存，两组之间不干净。
  **一个配置一个进程**，是最省心也最不容易出错的隔离方式。

跑法：
    python -m eval.compare_expand                 # 默认 none vs neighbor(w2/cap3000)
    python -m eval.compare_expand --window 1 --cap 2000

产物：
    eval/l2_none.json / eval/l2_neighbor.json + 终端对照表
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def run_arm(name: str, env_extra: dict, repeat: int, out: Path, questions: str | None = None) -> dict:
    """起一个子进程跑单臂，返回它写出的 json。"""
    env = {**os.environ, **env_extra}
    cmd = [sys.executable, "-m", "eval.run_l2_arm",
           "--repeat", str(repeat), "--out", str(out)]
    if questions:
        cmd += ["--questions", questions]
    print(f"\n=== 跑 {name} ===")
    print("  env:", " ".join(f"{k}={v}" for k, v in env_extra.items()) or "(默认 none)")
    r = subprocess.run(cmd, env=env)
    if r.returncode != 0:
        raise SystemExit(f"{name} 失败（exit {r.returncode}），先看上面的报错")
    return json.loads(out.read_text(encoding="utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--window", type=int, default=2)
    ap.add_argument("--cap", type=int, default=3000)
    ap.add_argument("--index", default=os.getenv("AGENT_INDEX", "data/index_v5.npz"))
    ap.add_argument("--questions", default=None,
                    help="题库；建议只给含 keys 的题（eval/questions.jsonl 的 10 题），synth 题无 keys 无法判分")
    args = ap.parse_args()

    base = {"AGENT_INDEX": args.index}
    arms = [
        ("none", {**base, "AGENT_EXPAND": "none"}, Path("eval/l2_none.json")),
        ("neighbor", {**base,
                      "AGENT_EXPAND": "neighbor",
                      "AGENT_EXPAND_WINDOW": str(args.window),
                      "AGENT_EXPAND_MAX_CHARS": str(args.cap)},
         Path("eval/l2_neighbor.json")),
    ]

    results = {name: run_arm(name, env, args.repeat, out, args.questions)
               for name, env, out in arms}

    # ---- 对照表 ----
    a, b = results["none"], results["neighbor"]
    print("\n\n## L2 对照：上下文扩展 on/off\n")
    print("| 指标 | none | neighbor(w=%d/cap=%d) | 变化 |" % (args.window, args.cap))
    print("|---|---|---|---|")

    def row(label, key, fmt="{:.2%}", delta=True):
        va, vb = a.get(key), b.get(key)
        if va is None or vb is None:
            print(f"| {label} | {va} | {vb} | — |")
            return
        d = f"{vb - va:+.2%}" if isinstance(va, float) and delta else ""
        print(f"| {label} | {fmt.format(va)} | {fmt.format(vb)} | {d} |")

    row("答案命中率", "answer_ok_rate")
    row("带引用率", "cited_rate")
    print("| **虚构引用数** | %s | %s | %s |" % (a.get("halluc", "?"), b.get("halluc", "?"),
                                                 "⚠️ 增加了" if (b.get("halluc") or 0) > (a.get("halluc") or 0) else "ok"))
    row("平均步数", "avg_steps", "{:.2f}", delta=False)
    row("平均上下文（字符）", "avg_ctx_chars", "{:.0f}", delta=False)
    row("平均单题耗时（ms）", "avg_ms", "{:.0f}", delta=False)
    print(f"| 总耗时（s） | {a.get('wall_seconds')} | {b.get('wall_seconds')} | — |")

    # ---- 三道硬门禁 ----
    print("\n### 门禁检查")
    ok = True
    if (b.get("halluc") or 0) > (a.get("halluc") or 0):
        ok = False
        print("- ❌ **虚构引用增加**：扩展块可能漏进了 sources。先查 `context.format_for_model` 的 sources 逻辑。")
    if (b.get("answer_ok_rate") or 0) <= (a.get("answer_ok_rate") or 0):
        ok = False
        print("- ❌ **答案命中率没有提升**：proxy 显示 +6.9pp，L2 没体现 → 模型可能没用到补充块，或补充块太长稀释了注意力。")
    if (b.get("avg_ctx_chars") or 0) > 2 * (a.get("avg_ctx_chars") or 1) * 2:
        print("- ⚠️ 上下文超过 4 倍，检查 `max_items` 与 `max_chars` 是否同时生效。")
    print("- ✅ 三项门禁通过" if ok else "- 见上")

    Path("eval/l2_compare.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n明细已写入 eval/l2_compare.json")


if __name__ == "__main__":
    main()
