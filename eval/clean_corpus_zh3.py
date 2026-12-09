import json, re, sys
from pathlib import Path
sys.path.insert(0, r"D:\agent-rag")
from app.ingest import split_text

SRC = Path(r"D:\agent-rag\data\append-raw4")
DST = Path(r"D:\agent-rag\data\append-v4-cand")
DST.mkdir(exist_ok=True)

def clean(text):
    text = re.sub(r"\A---.*?\n---\n", "", text, flags=re.S)
    text = re.sub(r"\$\$.*?\$\$", "\n", text, flags=re.S)
    text = re.sub(r"<img[^>]*>", "", text)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)
    text = re.sub(r"^\s*\[!\[.*$", "", text, flags=re.M)
    text = re.sub(r"<[^>\n]{1,60}>", "", text)
    text = re.sub(r"\{\*.*?\*\}", "", text)
    text = re.sub(r"^\s*///.*$", "", text, flags=re.M)
    ls, out, i, n = text.splitlines(), [], 0, len(text.splitlines())
    while i < n:
        if ls[i].strip().startswith("```"):
            j = i + 1
            while j < n and not ls[j].strip().startswith("```"):
                j += 1
            if j - i - 1 > 20:
                i = j + 1 if j < n else j
                continue
        out.append(ls[i]); i += 1
    text = "\n".join(out)
    final = []
    for p in re.split(r"\n\s*\n", text):
        p = p.strip()
        if not p:
            continue
        if len(p) <= 450:
            final.append(p); continue
        cur = ""
        for s in [x for x in re.split(r"(?<=[。！？!?])", p) if x]:
            if cur and len(cur) + len(s) > 450:
                final.append(cur); cur = s
            else:
                cur += s
        if cur:
            final.append(cur)
    return re.sub(r"\n{3,}", "\n\n", "\n\n".join(final)).strip() + "\n"

rows = []
for p in sorted(SRC.glob("*.md")):
    t = clean(p.read_text(encoding="utf-8", errors="replace"))
    (DST / p.name).write_text(t, encoding="utf-8")
    n = re.sub(r"`[^`]*`", " ", t)
    n = re.sub(r"https?://\S+", " ", n)
    n = re.sub(r"[|#*>\-\[\]()!{}]", " ", n)
    c = sum(1 for x in n if "\u4e00" <= x <= "\u9fff")
    l = sum(1 for x in n if x.isascii() and x.isalpha())
    rows.append({"f": p.name, "b": len(split_text(t)), "pct": 100 * c / max(c + l, 1), "cjk": c, "chars": len(t)})

Path(r"C:\Users\ROG\AppData\Local\Temp\cand5.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
ok = [r for r in rows if r["pct"] >= 60 and r["b"] >= 2]
print(f"raw3: {len(rows)} 篇清洗完成；纯度>=60% 且 >=2 块: {len(ok)} 篇 / {sum(r['b'] for r in ok)} 块")
