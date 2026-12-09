"""三臂对比：单次检索 / Agent 多轮 / 条件重试（同一批题、同一检索配置）。

输入是三个 run_* 脚本写出的 rows json，按 (id, rep) 配对。
比例给 Wilson 95%CI，两臂差异用精确 McNemar（只数翻转的样本）。

注意：同一题重复 2 轮不是独立样本，行级 n 会略微高估信息量；
所以同时给"两轮都对"的严格口径（每题 1 票），两种口径一致才算稳。

跑法：
    .venv/Scripts/python.exe -m eval.compare_arms \
        --single eval/l2_single47.json --agent eval/l2_agent47.json --retry eval/l2_retry47.json
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from eval.stats import mcnemar_exact, wilson_ci


def load(path: str) -> dict[tuple[str, int], dict]:
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    return {(r["id"], r.get("rep", 0)): r for r in rows}


def line(label: str, rows: list[dict], searches: bool) -> str:
    n = len(rows)
    ok = sum(1 for r in rows if r["answer_ok"])
    lo, hi = wilson_ci(ok, n)
    extra = ""
    if searches:
        trig = sum(1 for r in rows if r.get("triggered"))
        extra = (f"  触发 {100*trig/n:.0f}%  检索 {sum(r.get('searches', 0) for r in rows)/n:.2f} 次")
    ms = sum(r.get("elapsed_ms", 0) for r in rows) / n
    err = sum(1 for r in rows if r.get("terminated_by") == "error" or r.get("error"))
    return (f"{label:<28} {ok}/{n} = {100*ok/n:5.1f}% (95%CI {100*lo:.1f}–{100*hi:.1f}%)"
            f"{extra}  {ms:.0f}ms  err={err}")


def strict(rows: list[dict]) -> tuple[int, int]:
    """每题 1 票：所有重复轮次都对才算对。"""
    by = defaultdict(list)
    for r in rows:
        by[r["id"]].append(bool(r["answer_ok"]))
    return sum(1 for v in by.values() if all(v)), len(by)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--single", default="eval/l2_single47.json")
    ap.add_argument("--agent", default="eval/l2_agent47.json")
    ap.add_argument("--retry", default="eval/l2_retry47.json")
    a = ap.parse_args()

    arms = {"single": load(a.single), "agent": load(a.agent), "retry": load(a.retry)}
    keys = sorted(set.intersection(*(set(v) for v in arms.values())))
    print(f"对齐样本 {len(keys)} 行（{len({k[0] for k in keys})} 题）\n")
    for name, rows in arms.items():
        rs = [rows[k] for k in keys]
        print(line(name, rs, searches=name != "single"))
        sk, sn = strict(rs)
        lo, hi = wilson_ci(sk, sn)
        print(f"{'':28} 严格口径（两轮都对）: {sk}/{sn} = {100*sk/sn:.1f}% "
              f"(95%CI {100*lo:.1f}–{100*hi:.1f}%)")

    print()
    for x, y in [("single", "agent"), ("agent", "retry"), ("single", "retry")]:
        a1 = [arms[x][k]["answer_ok"] for k in keys]
        b1 = [arms[y][k]["answer_ok"] for k in keys]
        n01, n10, p = mcnemar_exact(a1, b1)
        print(f"{x} → {y}: 仅{y}对 {n01} / 仅{x}对 {n10}  McNemar p={p:.3f}")

    # 条件重试的救回细节
    print("\n条件重试翻转明细（retry vs agent）：")
    for k in keys:
        ra, rb = arms["agent"][k], arms["retry"][k]
        if ra["answer_ok"] != rb["answer_ok"]:
            print(f"  {k[0]}#{k[1]} agent={'✓' if ra['answer_ok'] else '✗'} "
                  f"retry={'✓' if rb['answer_ok'] else '✗'} 触发={rb.get('triggered')} "
                  f"检索{ra.get('searches')}→{rb.get('searches')}")
    # 触发但没救回 / 该触发没触发
    print("\n触发分布：")
    trig = [k for k in keys if arms["retry"][k].get("triggered")]
    print(f"  触发 {len(trig)}/{len(keys)} 行，其中答对 "
          f"{sum(1 for k in trig if arms['retry'][k]['answer_ok'])} 行")


if __name__ == "__main__":
    main()
