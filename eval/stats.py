"""统计工具：Wilson 置信区间 + 配对 McNemar（精确二项）。

为什么需要：
  - 比例类指标必须带区间。n=30 时"100%"的 95%CI 下界只有 88.6%；n=72 时
    "48.6% vs 55.6%" 的区间大幅重叠，不能直接说"提升"。
  - 同一批题上比较两个配置，应当用配对检验：只看翻转的题（一个对一个错），
    精确二项检验在样本量小时比卡方更稳。

用法（库）：
    from eval.stats import wilson_ci, mcnemar_exact, report_row
用法（命令行自检）：
    .venv/Scripts/python.exe -m eval.stats
"""
from __future__ import annotations

import math
from math import comb


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """比例的 Wilson 95% 置信区间（比正态近似在极端比例下更稳）。"""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def mcnemar_exact(a: list[bool], b: list[bool]) -> tuple[int, int, float]:
    """配对检验。a/b 是同一批样本上两个配置的对错序列。

    返回 (仅 b 对, 仅 a 对, 精确二项 p)。
    只统计不一致对（n01/n10），H0: 两者无差异 → 不一致对五五开。
    """
    n01 = sum(1 for x, y in zip(a, b) if not x and y)   # a 错 b 对
    n10 = sum(1 for x, y in zip(a, b) if x and not y)   # a 对 b 错
    n = n01 + n10
    if n == 0:
        return (0, 0, 1.0)
    tail = sum(comb(n, k) for k in range(min(n01, n10) + 1)) / (2 ** n)
    return (n01, n10, min(1.0, 2 * tail))


def report_row(label: str, k: int, n: int) -> str:
    lo, hi = wilson_ci(k, n)
    return f"{label}: {k}/{n} = {100*k/n:.1f}% (95%CI {100*lo:.1f}–{100*hi:.1f}%)"


if __name__ == "__main__":
    print(report_row("L2 主链路", 30, 30))
    print(report_row("L2 有依据", 28, 30))
    print(report_row("L2 基线", 19, 30))
    print(report_row("L1 RRF", 40, 72))
    print(report_row("L1 向量", 35, 72))
    print()
    # 用 §0.3 的翻转数自检
    print("向量→RRF+先验:", mcnemar_exact([True] * 2 + [False] * 9, [False] * 2 + [True] * 9))
    print("全栈 vs 基线 :", mcnemar_exact([True] * 2 + [False] * 18, [False] * 2 + [True] * 18))
