import glob, json, re, shutil, sys
from pathlib import Path
sys.path.insert(0, r"D:\agent-rag")
from app.ingest import split_text

APPEND = Path(r"D:\agent-rag\data\append")
POOL = Path(r"D:\agent-rag\data\append-v4-cand")
NEED = 260

def bsh(t):
    b = re.sub(r"\s+", "", t)
    return {b[i:i+40] for i in range(0, max(len(b) - 40, 1), 20)}

kept = [bsh(p.read_text(encoding="utf-8")) for p in APPEND.glob("*.md")]
cands = []
for f in json.loads(Path(r"C:\Users\ROG\AppData\Local\Temp\cand5.json").read_text(encoding="utf-8")):
    p = POOL / f["f"]
    if not p.exists() or f["pct"] < 55 or not (2 <= f["b"] <= 40):
        continue
    cands.append((f["pct"], f["cjk"], f["b"], p, bsh(p.read_text(encoding="utf-8"))))
cands.sort(key=lambda x: (-x[0], -x[1]))

picked, total = [], 0
for pct, cjk, b, p, sh in cands:
    if total + b > NEED + 10:
        continue
    if any(len(sh & k) / max(min(len(sh), len(k)), 1) > 0.28 for k in kept):
        continue
    picked.append(p); total += b; kept.append(sh)
    if total >= NEED - 10:
        break

for p in picked:
    shutil.move(str(p), str(APPEND / p.name))
print(f"补入 {len(picked)} 篇 / {total} 块；append 文件 {len(list(APPEND.glob('*.md')))}；预计总 {9740 + total}")
print([p.name[:34] for p in picked])
