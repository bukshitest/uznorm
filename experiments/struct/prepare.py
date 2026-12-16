# -*- coding: utf-8 -*-
"""Oltin tuzilmali korpus: uz.javascript.info Markdown manbalaridan hujjatlar yigʻish.
Hujjat = bob (index.md sarlavhasi, 1-daraja) + uning ketma-ket ≤4 ta maqolasi (2-daraja),
maqola ichidagi ## → 3-daraja, ### → 4-daraja. Natija: corpus/gold/*.json"""
import os, re, json, glob, random

SRC = "data/uz.javascript.info"
OUT = "data/corpus/gold"; os.makedirs(OUT, exist_ok=True)
UZ = set("va bu uchun bilan boʻladi bo'ladi ham agar emas mumkin qilish kerak yoki lekin".split())
EN = set("the and is to of that this with for you are".split())

def inline(t):
    t = re.sub(r"<info:[^>]+>", "", t)
    t = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", t)
    t = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", t)
    t = re.sub(r"`(?:pattern|subject|match|string):([^`]*)`", r"\1", t)
    t = re.sub(r"`([^`]*)`", r"\1", t)
    t = re.sub(r"\*\*([^*]+)\*\*", r"\1", t); t = re.sub(r"\*([^*]+)\*", r"\1", t)
    t = re.sub(r"<[^>]+>", "", t)
    return re.sub(r"\s+", " ", t).strip()

def parse_md(text, shift):
    """Markdown → bloklar. shift: sarlavha darajasiga qoʻshiladigan son."""
    blocks, para, code, in_code = [], [], [], False
    def flush():
        if para:
            s = inline(" ".join(para))
            if s: blocks.append({"type": "p", "text": s})
            para.clear()
    for line in text.splitlines():
        if line.strip().startswith("```"):
            if in_code:
                c = "\n".join(code).strip()
                if c: blocks.append({"type": "code", "text": c})
                code.clear(); in_code = False
            else:
                flush(); in_code = True
            continue
        if in_code: code.append(line); continue
        m = re.match(r"^(#{1,4})\s+(.*)", line)
        if m:
            flush(); lvl = len(m.group(1)) + shift
            if lvl <= 4:
                h = inline(m.group(2))
                if h: blocks.append({"type": "h", "level": lvl, "text": h})
            continue
        if re.match(r"^\s*([-*+]|\d+\.)\s+", line):
            flush(); s = inline(re.sub(r"^\s*([-*+]|\d+\.)\s+", "", line))
            if s: blocks.append({"type": "li", "text": s})
            continue
        if line.startswith("|") or line.startswith(">") or line.startswith("```") or line.strip().startswith("[") and line.strip().endswith("]"):
            flush(); continue
        if not line.strip(): flush(); continue
        para.append(line.strip())
    flush()
    return blocks

def is_uz(text):
    w = re.findall(r"[a-zʻʼ'‘’]+", re.sub(r"```.*?```", "", text, flags=re.S).lower())
    return sum(x in UZ for x in w) > 2 * max(1, sum(x in EN for x in w))

docs = 0
for chap in sorted(glob.glob(SRC + "/*/*/index.md")):
    cdir = os.path.dirname(chap)
    ctext = open(chap, encoding="utf-8").read()
    m = re.search(r"^#\s+(.*)", ctext, flags=re.M)
    if not m: continue
    ctitle = inline(m.group(1))
    arts = []
    for a in sorted(glob.glob(cdir + "/*/article.md")):
        t = open(a, encoding="utf-8").read()
        if is_uz(t) and len(t.split()) > 150: arts.append(t)
    for k in range(0, len(arts), 4):
        part = arts[k:k + 4]
        if len(part) < 2: continue
        blocks = [{"type": "h", "level": 1, "text": ctitle}]
        intro = parse_md(ctext, 0)[1:3] if k == 0 else []
        blocks += [b for b in intro if b["type"] == "p"]
        for t in part: blocks += parse_md(t, 1)
        hs = [b for b in blocks if b["type"] == "h"]
        if len(hs) < 4: continue
        name = f"d{docs:03d}"
        json.dump({"id": name, "source": os.path.relpath(cdir, SRC), "blocks": blocks},
                  open(f"{OUT}/{name}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=0)
        docs += 1
print("hujjatlar:", docs)
import collections
L = collections.Counter(); W = 0
for f in glob.glob(OUT + "/*.json"):
    d = json.load(open(f, encoding="utf-8"))
    for b in d["blocks"]:
        if b["type"] == "h": L[b["level"]] += 1
        W += len(b["text"].split())
print("sarlavhalar:", dict(sorted(L.items())), "soʻzlar:", W)
