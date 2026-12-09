import re, sys
from pathlib import Path
sys.path.insert(0, r"D:\agent-rag")
from app.ingest import split_text

SRC = Path(r"D:\agent-rag\data\append-raw2")
DST = Path(r"D:\agent-rag\data\append-v3-cand")
DST.mkdir(parents=True, exist_ok=True)

def strip_long_fences(text):
    lines, out, dropped = text.splitlines(), [], 0
    i, n = 0, len(lines)
    while i < n:
        if lines[i].strip().startswith("```"):
            j = i + 1
            while j < n and not lines[j].strip().startswith("```"):
                j += 1
            if j - i - 1 > 20:
                dropped += 1
                i = j + 1 if j < n else j
                continue
        out.append(lines[i]); i += 1
    return "\n".join(out), dropped

def clean(text):
    st = {}
    text = re.sub(r"\A---.*?\n---\n", "", text, flags=re.S)          # frontmatter
    text = re.sub(r"\$\$.*?\$\$", "\n", text, flags=re.S)            # 块级公式
    text = re.sub(r"<img[^>]*>", "", text)                            # html 图
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)                  # md 图
    text = re.sub(r"^\s*\[!\[.*$", "", text, flags=re.M)              # badge 行
    text = re.sub(r"<[^>\n]{1,60}>", "", text)                        # 简单 html 标签
    text = re.sub(r"\{\*.*?\*\}", "", text)                           # d2l/fastapi 代码引用
    text = re.sub(r"^\s*///.*$", "", text, flags=re.M)                # admonition 标记
    text, st["fence"] = strip_long_fences(text)
    # 超长段落按句切
    paras = re.split(r"\n\s*\n", text)
    out, cnt = [], 0
    for p in paras:
        p = p.strip()
        if len(p) <= 450:
            if p: out.append(p)
            continue
        cnt += 1
        cur = ""
        for s in [x for x in re.split(r"(?<=[。！？!?])", p) if x]:
            if cur and len(cur) + len(s) > 450:
                out.append(cur); cur = s
            else:
                cur += s
        if cur: out.append(cur)
    st["para"] = cnt
    text = "\n\n".join(out)
    return re.sub(r"\n{3,}", "\n\n", text).strip() + "\n", st

def nl_pct(t):
    n = re.sub(r"`[^`]*`", " ", t)
    n = re.sub(r"https?://\S+", " ", n)
    n = re.sub(r"[|#*>\-\[\]()!{}]", " ", n)
    c = sum(1 for x in n if "\u4e00" <= x <= "\u9fff")
    l = sum(1 for x in n if x.isascii() and x.isalpha())
    return 100 * c / max(c + l, 1), c

rows = []
for p in sorted(SRC.glob("*.md")):
    raw = p.read_text(encoding="utf-8", errors="replace")
    txt, st = clean(raw)
    (DST / p.name).write_text(txt, encoding="utf-8")
    b = len(split_text(txt))
    pct, cjk = nl_pct(txt)
    rows.append({"f": p.name, "b": b, "pct": pct, "cjk": cjk, "chars": len(txt), **st})

def pref(n): return n.split("-")[0]
agg = {}
for r in rows:
    k = pref(r["f"])
    a = agg.setdefault(k, {"n": 0, "b": 0, "cjk": 0, "pct_sum": 0})
    a["n"] += 1; a["b"] += r["b"]; a["cjk"] += r["cjk"]; a["pct_sum"] += r["pct"]
print(f"{'来源':<12}{'篇数':>5}{'块数':>7}{'中文平均纯度':>10}")
for k, a in sorted(agg.items(), key=lambda x: -x[1]["b"]):
    print(f"{k:<12}{a['n']:>5}{a['b']:>7}{a['pct_sum']/a['n']:>9.0f}%")
print(f"\n合计 {len(rows)} 篇 / {sum(r['b'] for r in rows)} 块 / 中文字符 {sum(r['cjk'] for r in rows)}")
low = sorted([r for r in rows if r['pct'] < 50], key=lambda r: r['pct'])[:10]
print("纯度<50% 的低分样例:", [(r['f'][:34], round(r['pct']), r['b']) for r in low])
import json
Path(r"C:\Users\ROG\AppData\Local\Temp\cand3.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
