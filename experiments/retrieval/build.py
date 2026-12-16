# -*- coding: utf-8 -*-
"""uz.javascript.info → bo'limlar korpusi (sections.json) va topshiriq so'rovlari (queries.json)."""
import os, re, json, glob
SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "uz.javascript.info")
UZ = set("va bu uchun bilan bo'ladi boʻladi ham agar emas mumkin qilish kerak yoki lekin qanday nima".split())
EN = set("the and is to of that this with for you are".split())
def is_uz(t):
    w = re.findall(r"[a-zA-Zʻʼ']+", t.lower()); return sum(x in UZ for x in w) > sum(x in EN for x in w)
def inline(t):
    t = re.sub(r"\[iframe[^\]]*\]", "", t); t = re.sub(r"\[(?:online|smart|warn|summary)[^\]]*\]", "", t)
    t = re.sub(r"\[/?\w+\]", "", t); t = re.sub(r"<info:[^>]+>", "", t)
    t = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", t); t = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", t)
    t = re.sub(r"`(?:pattern|subject|match|string):([^`]*)`", r"\1", t); t = re.sub(r"`([^`]*)`", r"\1", t)
    t = re.sub(r"\*\*([^*]+)\*\*", r"\1", t); t = re.sub(r"\*([^*]+)\*", r"\1", t); t = re.sub(r"<[^>]+>", "", t)
    return re.sub(r"\s+", " ", t).strip()
def strip_code(text):
    return re.sub(r"```.*?```", " ", text, flags=re.S)
secs, queries = [], []
arts = sorted(glob.glob(SRC + "/**/article.md", recursive=True))
for a in arts:
    raw = open(a, encoding="utf-8").read()
    if not is_uz(raw): continue
    aid = os.path.relpath(os.path.dirname(a), SRC)
    cur = {"head": [], "body": []}; title = None; path = []
    def flush():
        body = inline(" ".join(cur["body"]))
        if cur["head"] and len(body.split()) >= 15:
            secs.append({"id": f"s{len(secs):05d}", "article": aid, "title": title,
                         "path": " > ".join(cur["head"]), "heading": cur["head"][-1], "text": body})
    for line in strip_code(raw).splitlines():
        m = re.match(r"^(#{1,4})\s+(.*)", line)
        if m:
            flush(); lv = len(m.group(1)); h = inline(m.group(2))
            if lv == 1: title = h
            path = path[:lv-1] + [h]; cur = {"head": list(path), "body": []}
        else:
            cur["body"].append(line)
    flush()
art_ok = {s["article"] for s in secs}
for t in sorted(glob.glob(SRC + "/**/task.md", recursive=True)):
    raw = open(t, encoding="utf-8").read()
    if not is_uz(raw): continue
    aid = os.path.relpath(os.path.dirname(os.path.dirname(t)), SRC)
    if aid not in art_ok: continue
    txt = strip_code(raw); txt = re.sub(r"^(?:muhimlik|importance):.*$", "", txt, flags=re.M); txt = txt.replace("---", " ")
    m = re.search(r"^#\s+(.*)$", txt, flags=re.M); ttl = inline(m.group(1)) if m else ""
    body = inline(re.sub(r"^#.*$", "", txt, flags=re.M))
    q = (ttl + ". " + body).strip(". ")
    if len(q.split()) < 3: continue
    queries.append({"qid": f"q{len(queries):03d}", "title": ttl, "text": q, "article": aid,
                    "task": os.path.relpath(t, SRC)})
json.dump(secs, open("sections.json", "w"), ensure_ascii=False, indent=0)
json.dump(queries, open("queries.json", "w"), ensure_ascii=False, indent=0)
import statistics as st
print("articles", len(art_ok), "sections", len(secs), "words", sum(len(s["text"].split()) for s in secs),
      "median sec len", st.median(len(s["text"].split()) for s in secs))
print("queries", len(queries), "median q len", st.median(len(q["text"].split()) for q in queries),
      "articles with queries", len({q["article"] for q in queries}))
print(queries[5]); 
