import json, shutil
from pathlib import Path

CAND = Path(r"D:\agent-rag\data\append-v3-cand")
APPEND = Path(r"D:\agent-rag\data\append")
OUT_EXCL = Path(r"D:\agent-rag\data\append-v3-cand\excluded")
OUT_EXCL.mkdir(exist_ok=True)

rows = json.loads(Path(r"C:\Users\ROG\AppData\Local\Temp\cand3.json").read_text(encoding="utf-8"))

MAX_PER_FILE = 30
QUOTA = {"rag": 320, "llmuni": 300, "prompteng": 80, "llmnote": 400, "selfllm": 260, "d2l": 170}

pool = [r for r in rows if r["pct"] >= 60 and 2 <= r["b"] <= MAX_PER_FILE]
by_src = {}
for r in pool:
    by_src.setdefault(r["f"].split("-")[0], []).append(r)

picked, total = [], 0
for src, quota in QUOTA.items():
    cands = sorted(by_src.get(src, []), key=lambda r: (-r["pct"], -r["cjk"]))
    got = 0
    for r in cands:
        if got + r["b"] > quota + 12:
            continue
        picked.append(r); got += r["b"]
        if got >= quota - 10:
            break
    print(f"{src:<10} 选取 {sum(1 for r in picked if r['f'].split('-')[0]==src):>3} 篇 / {got:>4} 块（配额 {quota}）")
    total += got

print(f"\n合计 {len(picked)} 篇 / {total} 块 → 加上现有 497 = {total + 497} 块")

picked_names = {r["f"] for r in picked}
for p in CAND.glob("*.md"):
    if p.name in picked_names:
        shutil.move(str(p), str(APPEND / p.name))
    else:
        shutil.move(str(p), str(OUT_EXCL / p.name))
print("append 文件数 =", len(list(APPEND.glob("*.md"))))
