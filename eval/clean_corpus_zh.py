"""清洗 append-raw → append-v2 候选，并用项目真实 split_text 测块数。"""
import re
import sys
from pathlib import Path

sys.path.insert(0, r"D:\agent-rag")
from app.ingest import split_text

SRC = Path(r"D:\agent-rag\data\append-raw")
DST = Path(r"D:\agent-rag\data\append-v2")
DST.mkdir(parents=True, exist_ok=True)

ANCHOR = re.compile(r"\s*\{\s*#[^}]*\}\s*$")
INCLUDE = re.compile(r"^\s*\{\*.*\*\}\s*$", re.M)
ADMON_OPEN = re.compile(r"^///\s*(tip|note|warning|info|check|danger|details)\b[^\n]*$", re.M)
ADMON_CLOSE = re.compile(r"^///\s*$", re.M)
FRONTMATTER = re.compile(r"\A---.*?\n---\n", re.S)
DFN = re.compile(r"</?dfn[^>]*>")

def strip_long_fences(text: str) -> tuple[str, int]:
    lines, out, dropped = text.splitlines(), [], 0
    i, n = 0, len(lines)
    while i < n:
        if lines[i].strip().startswith("```"):
            j = i + 1
            while j < n and not lines[j].strip().startswith("```"):
                j += 1
            content = j - i - 1
            if content > 20:
                dropped += 1
                i = j + 1 if j < n else j
                continue
        out.append(lines[i])
        i += 1
    return "\n".join(out), dropped

def split_long_paras(text: str, cap: int = 450) -> tuple[str, int]:
    paras = re.split(r"\n\s*\n", text)
    out, cnt = [], 0
    for p in paras:
        p = p.strip()
        if len(p) <= cap:
            out.append(p)
            continue
        cnt += 1
        sents = [s for s in re.split(r"(?<=[。！？!?])", p) if s]
        cur = ""
        for s in sents:
            if cur and len(cur) + len(s) > cap:
                out.append(cur)
                cur = s
            else:
                cur += s
        if cur:
            out.append(cur)
    return "\n\n".join(x for x in out if x), cnt

def clean(name: str, text: str) -> tuple[str, dict]:
    stats = {"fence": 0, "para": 0}
    text = FRONTMATTER.sub("", text)
    text = INCLUDE.sub("", text)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)     # 图片
    text = DFN.sub("", text)
    text = ADMON_OPEN.sub("", text)
    text = ADMON_CLOSE.sub("", text)
    text = "\n".join(ANCHOR.sub("", l) for l in text.splitlines())
    text, stats["fence"] = strip_long_fences(text)
    text, stats["para"] = split_long_paras(text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip() + "\n"
    return text, stats

rows = []
for p in sorted(SRC.glob("*.md")):
    raw = p.read_text(encoding="utf-8", errors="replace")
    out, stats = clean(p.name, raw)
    (DST / p.name).write_text(out, encoding="utf-8")
    blocks = len(split_text(out))
    cjk = sum(1 for c in out if "\u4e00" <= c <= "\u9fff")
    latin = sum(1 for c in out if c.isascii() and c.isalpha())
    rows.append({"file": p.name, "chars": len(out), "cjk_pct": round(100 * cjk / max(len(out), 1)),
                 "blocks": blocks, **stats})

rows.sort(key=lambda r: -r["blocks"])
for r in rows:
    print(f"{r['file'][:52]:54} {r['chars']:>6}字 cjk{r['cjk_pct']:>3}% → {r['blocks']:>3} 块  (fence-{r['fence']} para-{r['para']})")
print(f"\n文件数={len(rows)} 总块数={sum(r['blocks'] for r in rows)} 总字符={sum(r['chars'] for r in rows)}")
