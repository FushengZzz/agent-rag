import glob, re, sys
from pathlib import Path
from collections import Counter, defaultdict
sys.path.insert(0, r"D:\agent-rag")
from app.ingest import split_text

files = [Path(p) for p in glob.glob(r"D:\agent-rag\data\append\*.md")]
DUP_DIR = Path(r"D:\agent-rag\data\append-dedup-excluded"); DUP_DIR.mkdir(exist_ok=True)

NAV = re.compile(r"(_sidebar|README|readme|SUMMARY|目录)\.md$", re.I)

def metrics(p):
    t = p.read_text(encoding="utf-8")
    n = re.sub(r"`[^`]*`", " ", t)
    n = re.sub(r"https?://\S+", " ", n)
    c = sum(1 for x in n if "\u4e00" <= x <= "\u9fff")
    l = sum(1 for x in n if x.isascii() and x.isalpha())
    body = re.sub(r"\s+", "", t)
    sh = {body[i:i+40] for i in range(0, max(len(body) - 40, 1), 20)}
    return {"p": p, "b": len(split_text(t)), "pct": 100 * c / max(c + l, 1), "cjk": c, "sh": sh}

M = [metrics(p) for p in files]

# 1) 导航/说明文件
nav = [m for m in M if NAV.search(m["p"].name)]
for m in nav:
    m["p"].rename(DUP_DIR / m["p"].name)
print(f"移除导航/README 文件 {len(nav)} 篇")

rest = [m for m in M if m not in nav]
# 2) 近重复聚类：相似度 > 0.30 视为模板复用，保留纯度最高/块最多者
rest.sort(key=lambda m: (-m["pct"], -m["cjk"]))
kept, dropped = [], []
for m in rest:
    dup = None
    for k in kept:
        small = min(len(m["sh"]), len(k["sh"]))
        if small and len(m["sh"] & k["sh"]) / small > 0.30:
            dup = k
            break
    if dup:
        dropped.append((m, dup))
    else:
        kept.append(m)

for m, k in dropped:
    m["p"].rename(DUP_DIR / m["p"].name)
print(f"近重复移除 {len(dropped)} 篇（总保留 {len(kept)} 篇，块 {sum(m['b'] for m in kept)}）")
for m, k in dropped[:10]:
    small = min(len(m["sh"]), len(k["sh"]))
    print(f"  {100*len(m['sh']&k['sh'])/max(small,1):>3.0f}% 去掉 {m['p'].name[:44]}  (保留 {k['p'].name[:40]})")
print("预计剩余块数（append）= ", sum(m["b"] for m in kept))
