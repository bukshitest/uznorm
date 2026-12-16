# -*- coding: utf-8 -*-
"""
uzstruct — oʻzbek tilidagi taʼlimiy hujjatlarni (DOCX, PDF) boʻlimlarga ajratish va metamaʼlumot olish.

Bosqichlar:
  1) parse_docx / parse_pdf : hujjat → bloklar (matn + koʻrinish belgilari)
  2) features               : har bir blok uchun u1–u10 belgilar; andozalar N′ (uznorm) kanonik matnida tekshiriladi
  3) HeadingModel           : sarlavha ehtimoli h(b) = σ(w·u + w0)  (logistik regressiya)
  4) assign_levels          : sarlavhalar uslub imzosi boʻyicha guruhlanib, darajaga ajratiladi
  5) build_tree             : stek algoritmi bilan boʻlimlar daraxti (har bir blok aynan bitta boʻlimga)
  6) metadata               : sarlavha, yozuv, tur, kalit soʻzlar (Dublin Core maydonlari)
"""
import re, statistics, collections, math
import uznorm as Z

# ------------------------------------------------------------------ 1. tahlil
def parse_docx(path):
    from docx import Document
    d = Document(path); out = []
    for p in d.paragraphs:
        t = p.text.strip()
        if not t: continue
        sname = (p.style.name or "") if p.style is not None else ""
        sizes, bold, ital, mono, n = [], 0, 0, 0, 0
        for r in p.runs:
            k = len(r.text.strip())
            if not k: continue
            sz = r.font.size.pt if r.font.size else (p.style.font.size.pt if p.style is not None and p.style.font.size else None)
            if sz: sizes.append(sz)
            b = r.bold if r.bold is not None else (p.style.font.bold if p.style is not None else False)
            bold += k * bool(b); ital += k * bool(r.italic); n += k
            mono += k * bool(r.font.name and ("Courier" in r.font.name or "Mono" in r.font.name))
        al = p.alignment
        out.append({"text": t, "size": max(sizes) if sizes else None, "bold": bold / n if n else 0,
                    "italic": ital / n if n else 0, "mono": mono / n if n else 0,
                    "center": 1.0 if (al is not None and int(al) == 1) else 0.0,
                    "style": sname, "space_before": (p.paragraph_format.space_before.pt if p.paragraph_format.space_before else 0)})
    return out

def parse_pdf(path):
    import pymupdf
    out = []
    with pymupdf.open(path) as doc:
        for page in doc:
            W = page.rect.width
            for b in page.get_text("dict")["blocks"]:
                if b.get("type") != 0: continue
                spans = [s for l in b["lines"] for s in l["spans"] if s["text"].strip()]
                if not spans: continue
                t = " ".join(" ".join(s["text"] for s in l["spans"]).strip() for l in b["lines"]).strip()
                t = re.sub(r"\s+", " ", t)
                n = sum(len(s["text"].strip()) for s in spans)
                bold = sum(len(s["text"].strip()) for s in spans if (s["flags"] & 16) or "Bold" in s["font"]) / n
                ital = sum(len(s["text"].strip()) for s in spans if (s["flags"] & 2) or "Italic" in s["font"]) / n
                mono = sum(len(s["text"].strip()) for s in spans if "Courier" in s["font"] or "Mono" in s["font"]) / n
                size = max(round(s["size"], 1) for s in spans)
                x0, x1 = b["bbox"][0], b["bbox"][2]
                center = 1.0 if (abs((x0 + x1) / 2 - W / 2) < 0.03 * W and (x1 - x0) < 0.8 * W) else 0.0
                out.append({"text": t, "size": size, "bold": bold, "italic": ital, "mono": mono,
                            "center": center, "style": "", "space_before": 0})
    return out

# ------------------------------------------------------------------ 2. belgilar
NUM_DEC = re.compile(r"^(\d+(?:\.\d+)*)\.?\s+\S")
NUM_WORD = re.compile(r"^(\d+)\s*-\s*(bob|mavzu|maʼruza|qism|boʻlim|amaliy|laboratoriya|seminar)\b")
NUM_WORD2 = re.compile(r"^(bob|mavzu|maʼruza|qism|boʻlim)\s+\d+")
ROMAN = re.compile(r"^[ivxlc]+\.?\s+(bob|qism|boʻlim)\b")
KEYS = ("kiriş", "xulosa", "reja", "foydalanilgan adabiyotlar", "adabiyotlar", "mashqlar", "vazifalar",
        "nazorat savollari", "test savollari", "glossariy", "muqaddima", "annotatsiya")

def canon(t, use_norm=True):
    """Blok matnining kanonik nusxasi: soʻzlar N′ bilan almashtiriladi, raqam va tinish belgilari saqlanadi."""
    if not use_norm:
        return t.lower()
    if not t: return ""
    u = Z.U(t); norm = Z.normalize(t); it = iter(norm)
    return Z.TOKEN.sub(lambda m: next(it, m.group(0)), u)

def numbering_depth(c, raw):
    m = NUM_WORD.match(c) or NUM_WORD2.match(c) or ROMAN.match(c)
    if m: return 1
    m = NUM_DEC.match(raw.strip())
    if m and len(raw.split()) <= 20: return m.group(1).count(".") + 1
    return 0

def features(blocks, use_norm=True, use_style=True):
    sizes = [b["size"] for b in blocks if b["size"] and len(b["text"].split()) > 8 and b["mono"] < .5]
    body = statistics.mode(sizes) if sizes else 12.0
    F = []
    for i, b in enumerate(blocks):
        raw = b["text"]; c = canon(raw, use_norm); w = len(raw.split())
        letters = [ch for ch in raw if ch.isalpha()]
        caps = sum(ch.isupper() for ch in letters) / len(letters) if letters else 0
        nd = numbering_depth(c, raw) if use_norm else (1 if re.match(r"^\d+\s*-\s*(bob|mavzu)\b", raw.lower()) else (NUM_DEC.match(raw.strip()).group(1).count(".") + 1 if NUM_DEC.match(raw.strip()) and w <= 20 else 0))
        key = any(c.startswith(k) for k in KEYS) if use_norm else any(raw.lower().startswith(k) for k in ("kirish", "xulosa", "reja", "adabiyotlar", "mashqlar"))
        sty = 0.0
        if use_style and re.match(r"(heading|sarlavha|заголовок|title)", b["style"].lower()): sty = 1.0
        nxt = blocks[i + 1] if i + 1 < len(blocks) else None
        F.append([
            (b["size"] or body) / body - 1.0,          # u1 shrift nisbati
            b["bold"],                                  # u2 qalinlik
            b["italic"],                                # u3 kursiv
            caps if w >= 1 else 0,                      # u4 bosh harflar ulushi
            b["center"],                                # u5 markazlash
            1.0 if nd else 0.0,                         # u6 raqamlanish
            min(w, 30) / 30.0,                          # u7 uzunlik
            1.0 if raw.rstrip()[-1:] in ".;,:" else 0., # u8 tinish belgisi bilan tugash
            1.0 if raw.rstrip().endswith(":") else 0.,  # u9 ikki nuqta
            1.0 if key else 0.0,                        # u10 kalit soʻz
            sty,                                        # u11 Word sarlavha uslubi
            b["mono"],                                  # u12 kod (monoshrift)
            1.0 if (nxt and (nxt["size"] or body) < (b["size"] or body)) else 0.0,  # u13 keyingi blok kichikroq
        ])
    return F, body

FEATURE_NAMES = ["u1 shrift nisbati", "u2 qalin", "u3 kursiv", "u4 bosh harf", "u5 markaz", "u6 raqamlanish",
                 "u7 uzunlik", "u8 tinish belgisi", "u9 ikki nuqta", "u10 kalit soʻz", "u11 uslub", "u12 monoshrift",
                 "u13 keyingisi kichik"]

# ------------------------------------------------------------------ 3. model
class HeadingModel:
    def __init__(self, w=None, b=0.0, tau=0.5): self.w, self.b, self.tau = w, b, tau
    def fit(self, X, y, C=1.0):
        from sklearn.linear_model import LogisticRegression
        m = LogisticRegression(C=C, max_iter=2000, class_weight="balanced").fit(X, y)
        self.w, self.b = list(m.coef_[0]), float(m.intercept_[0]); return self
    def prob(self, x): return 1 / (1 + math.exp(-(sum(a * b for a, b in zip(self.w, x)) + self.b)))
    def predict(self, X): return [self.prob(x) >= self.tau for x in X]

# ------------------------------------------------------------------ 4. darajalar
def assign_levels(blocks, F, is_h, body):
    """Sarlavhalarni darajalarga ajratish.
    1) Word uslubi boʻlsa (Heading N) — daraja shundan olinadi.
    2) Shrift oʻlchamlari barqarorlashtiriladi: kam uchraydigan oʻlcham (sarlavhalarning <10%) unga ±1 pt yaqin
       koʻp uchraydigan oʻlchamga qoʻshiladi (muallifning tasodifiy nomuvofiqligi).
    3) Raqamlangan sarlavhalar raqam chuqurligi boʻyicha tartiblanadi. Raqamsiz sarlavha yuqori darajaga joylanadi,
       agar u birinchi raqamli sarlavhadan oldin kelsa yoki shrifti eng yuqori raqamli darajaning odatiy
       oʻlchamidan katta yoki bosh harfli boʻlsa; qolgan raqamsizlar quyiroqqa joylanadi.
    4) Bir guruh ichida tartib: oʻlcham ↓, bosh harf ↓, markaz ↓, kursiv ↑."""
    H = [i for i in range(len(blocks)) if is_h[i]]
    out = {}
    if not H: return out
    sty = {}
    for i in H:
        m = re.match(r"(heading|sarlavha)\s*(\d)", blocks[i]["style"].lower())
        if m: sty[i] = int(m.group(2))
    if len(sty) >= 0.8 * len(H):
        for i in H: out[i] = sty.get(i, max(sty.values()) if sty else 1)
        return out
    size = {i: round(blocks[i]["size"] or body) for i in H}
    cnt = collections.Counter(size.values())
    freq = [s for s, c in cnt.items() if c >= 0.1 * len(H)]
    for i in H:
        if size[i] not in freq and i != H[0]:        # hujjat nomi (birinchi sarlavha) oʻz oʻlchamida qoladi
            near = [f for f in freq if abs(f - size[i]) <= 1]
            if near: size[i] = min(near, key=lambda f: (abs(f - size[i]), -cnt[f]))
    nd = {i: numbering_depth(canon(blocks[i]["text"]), blocks[i]["text"]) for i in H}
    caps = {i: F[i][3] >= .8 and sum(ch.isalpha() for ch in blocks[i]["text"]) >= 6 for i in H}   # «|| (YOKI)» kabi qisqa qisqartmalar hisobga olinmaydi
    def look(i): return (-size[i], -int(caps[i]), -blocks[i]["center"], blocks[i]["italic"] > .5)
    numbered = [i for i in H if nd[i]]
    if len(numbered) >= 0.3 * len(H):
        dmin = min(nd[i] for i in numbered)
        top = collections.Counter(size[i] for i in numbered if nd[i] == dmin).most_common(1)[0][0]
        first_num = min(numbered)
        upper = [i for i in H if not nd[i] and (size[i] > top or caps[i] or i < first_num)]
        lower = [i for i in H if not nd[i] and i not in upper]
        groups = sorted({look(i) for i in upper})
        lv = {g: k + 1 for k, g in enumerate(groups)}
        base = len(groups)
        for i in upper: out[i] = lv[look(i)]
        for i in numbered: out[i] = base + nd[i]
        deepest = base + (max(nd.values()) if nd else 0)
        lg = sorted({look(i) for i in lower})
        for i in lower: out[i] = deepest + 1 + lg.index(look(i))
    else:
        groups = sorted({look(i) for i in H})
        for i in H: out[i] = groups.index(look(i)) + 1
    return out

# ------------------------------------------------------------------ 5. daraxt
def build_tree(blocks, levels):
    root = {"title": None, "level": 0, "blocks": [], "children": []}; stack = [root]
    for i, b in enumerate(blocks):
        if i in levels:
            L = levels[i]
            while stack[-1]["level"] >= L: stack.pop()
            node = {"title": b["text"], "level": L, "blocks": [i], "children": []}
            stack[-1]["children"].append(node); stack.append(node)
        else:
            stack[-1]["blocks"].append(i)
    return root

def sections(tree, path=()):
    """Daraxtdan (sarlavha yoʻli, bloklar) roʻyxati — indekslash uchun."""
    out = []
    for ch in tree["children"]:
        p = path + (ch["title"],)
        out.append((p, ch["blocks"])); out += sections(ch, p)
    return out

# ------------------------------------------------------------------ 6. metamaʼlumot
TYPES = [("amaliy maşğulot", "amaliy mashgʻulot"), ("laboratoriya işi", "laboratoriya ishi"), ("maʼruza", "maʼruza"),
         ("uslubiy körsatma", "uslubiy koʻrsatma"), ("öquv qöllanma", "oʻquv qoʻllanma"), ("darslik", "darslik"),
         ("mavzu", "maʼruza")]

def metadata(blocks, levels, F):
    text = " ".join(b["text"] for b in blocks if b["mono"] < .5)
    toks = Z.TOKEN.findall(Z.U(text))
    z = collections.Counter(s for _, s in Z.H(toks))
    kir = z["Kir"]; lat = z["L95"] + z["L26"]; tot = (kir + lat) or 1
    script = "aralash" if min(kir, lat) / tot >= .05 else ("Kir" if kir > lat else ("L26" if z["L26"] > z["L95"] * .02 else "L95"))
    # nom: hujjat boshidagi (birinchi 5 blok) eng yuqori darajali sarlavha, boʻlmasa eng katta shriftli blok
    head = [i for i in sorted(levels) if i < 5]
    if head:
        title = blocks[min(head, key=lambda i: (levels[i], i))]["text"]
    else:
        first = blocks[:5]
        title = max(first, key=lambda b: (b["size"] or 0))["text"] if first else ""
    c = " ".join(canon(blocks[i]["text"]) for i in sorted(levels)[:5]) + " " + canon(title)
    dtype = next((lab for key, lab in TYPES if key in c), "oʻquv materiali")
    return {"dc:title": title, "dc:language": "uz", "script": script, "dc:type": dtype,
            "sections": len(levels)}
