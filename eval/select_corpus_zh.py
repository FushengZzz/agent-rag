import re, shutil, sys
from pathlib import Path
sys.path.insert(0, r"D:\agent-rag")
from app.ingest import split_text

V2 = Path(r"D:\agent-rag\data\append-v2")
APPEND = Path(r"D:\agent-rag\data\append")
EXCL = Path(r"D:\agent-rag\data\append-v2\excluded")
EXCL.mkdir(exist_ok=True)
TARGET = 325

def nl_pct(t):
    t = re.sub(r"```.*?```", " ", t, flags=re.S)
    t = re.sub(r"`[^`]*`", " ", t)
    t = re.sub(r"https?://\S+", " ", t)
    t = re.sub(r"[|#*>\-\[\]()!{}]", " ", t)
    c = sum(1 for x in t if "\u4e00" <= x <= "\u9fff")
    l = sum(1 for x in t if x.isascii() and x.isalpha())
    return 100 * c / max(c + l, 1)

cands = []
for p in sorted(V2.glob("*.md")):
    t = p.read_text(encoding="utf-8")
    cands.append({"p": p, "blocks": len(split_text(t)), "pct": nl_pct(t), "chars": len(t)})

ok = [c for c in cands if c["pct"] >= 50 and c["blocks"] >= 3]
drop = [c for c in cands if c not in ok]
ok.sort(key=lambda c: (-c["pct"], -c["blocks"]))

picked, total = [], 0
for c in ok:
    if total + c["blocks"] > TARGET + 8:
        continue
    picked.append(c)
    total += c["blocks"]
    if total >= TARGET - 8:
        break

rest = [c for c in ok if c not in picked]
print(f"候选 {len(ok)} 篇；选中 {len(picked)} 篇 = {total} 块；纯度不足/过短 {len(drop)} 篇；未选入保留 {len(rest)} 篇")
print("未选（纯度或块数不达标）：")
for c in sorted(drop, key=lambda c: c["pct"])[:12]:
    print(f"  {c['pct']:>3.0f}% {c['blocks']:>2}块 {c['p'].name}")
print("选中清单：")
for c in sorted(picked, key=lambda c: c["p"].name):
    print(f"  {c['pct']:>3.0f}% {c['blocks']:>2}块 {c['p'].name}")

for c in picked:
    shutil.move(str(c["p"]), str(APPEND / c["p"].name))
for c in rest + drop:
    shutil.move(str(c["p"]), str(EXCL / c["p"].name))
print(f"\nappend 总数 = {len(list(APPEND.glob('*.md')))}")
