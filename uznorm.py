# -*- coding: utf-8 -*-
"""
uznorm — kirill, amaldagi lotin (1995) va yangi lotin (2026) yozuvidagi
oʻzbek matnlarini qidiruv uchun normallashtirish (N′ rejimi, soʻz asosisiz).

Bosqichlar: U → H → A → T → Φ  (maqoladagi 1-algoritm).
Soʻz asosini olish (M) tashqi qoʻshimcha ajratgich bilan ulanadi: normalize(text, stem=fn).
"""
import re, unicodedata

OKINA, TUTUQ = "ʻ", "ʼ"                    # ʻ  ʼ
APOS = set("'`‘’ʻʼ´")        # apostrof vazifasidagi belgilar
INVIS = dict.fromkeys(map(ord, "­​‌‍⁠﻿"), None)
DASH = dict.fromkeys(map(ord, "‐‑‒–—−"), "-")

# --- vizual oʻxshash harflar (kichik harf darajasida, U dan keyin)
CYR2LAT_HOMO = {"а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x"}
LAT2CYR_HOMO = {v: k for k, v in CYR2LAT_HOMO.items()}
CYR = set("абвгдеёжзийклмнопрстуфхцчшъыьэюяўқғҳщ")
LAT = set("abcdefghijklmnopqrstuvwxyz")
K = CYR - set(CYR2LAT_HOMO)            # bir maʼnoli kirill harflari
LAMBDA = LAT - set(LAT2CYR_HOMO)       # bir maʼnoli lotin harflari
OMEGA = set("öğşç")                    # faqat yangi lotinda

# --- kirill → amaldagi lotin (kontekstsiz qism)
C2L = {"а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "ё": "yo", "ж": "j", "з": "z", "и": "i",
       "й": "y", "к": "k", "л": "l", "м": "m", "н": "n", "о": "o", "п": "p", "р": "r", "с": "s",
       "т": "t", "у": "u", "ф": "f", "х": "x", "ч": "ch", "ш": "sh", "ъ": TUTUQ, "ь": "",
       "э": "e", "ю": "yu", "я": "ya", "ў": "o" + OKINA, "қ": "q", "ғ": "g" + OKINA, "ҳ": "h",
       "щ": "sh", "ы": "i"}
CYR_VOWELS = set("аеёиоуэюяў")

# Istisnolar lugʻati (namuna; toʻliq lugʻat alohida faylda yuritiladi)
EXC_CYR = {"октябрь": "oktabr", "сентябрь": "sentabr", "ноябрь": "noyabr", "декабрь": "dekabr"}
# o dan keyingi tutuq (oʻ emas): moʼjiza, moʼtadil ...
EXC_O_TUTUQ = {"mo" + TUTUQ + "jiza", "mo" + TUTUQ + "tadil", "mo" + TUTUQ + "tabar", "mo" + TUTUQ + "min"}

TOKEN = re.compile(r"[^\W\d_]+(?:[" + re.escape("".join(APOS)) + r"][^\W\d_]*)*|[" + re.escape("".join(APOS)) + r"][^\W\d_]+(?:[" + re.escape("".join(APOS)) + r"][^\W\d_]*)*", re.UNICODE)


def U(text):
    """Unicode tozalash: NFC, koʻrinmas belgilar, chiziqchalar, kichik harf."""
    t = unicodedata.normalize("NFC", text).translate(INVIS).translate(DASH)
    return t.lower()


def script(tok):
    """Tokenning yozuvi — (5)–(6) formulalar.
    'L26' | 'Kir' | 'L95' (aniq belgisi bor) | 'L95?' (faqat sh/ch: L26 da s+h boʻlishi mumkin) | None."""
    if any(c in OMEGA for c in tok):
        return "L26"
    k = sum(c in K for c in tok); l = sum(c in LAMBDA for c in tok)
    if k > l: return "Kir"
    if l > k:
        if re.search("[og][" + re.escape("".join(APOS)) + "]", tok):
            return "L95"
        if "sh" in tok or "ch" in tok:
            return "L95?"
        return "L95"
    return None


def H(tokens):
    """Yozuvni aniqlash va vizual oʻxshash harflarni tuzatish (2-algoritm, 1–3-qadamlar)."""
    z = [script(t) for t in tokens]
    strong = [s for s in z if s in ("Kir", "L95", "L26")]
    major = max(set(strong), key=strong.count) if strong else "L95"
    lat_strong = [s for s in z if s in ("L95", "L26")]
    lat_major = max(set(lat_strong), key=lat_strong.count) if lat_strong else "L95"
    out = []
    for t, s in zip(tokens, z):
        if s is None:
            s = major
        elif s == "L95?":
            s = lat_major            # sh/ch: gapdagi lotin yozuvlari koʻpchiligi boʻyicha
        if s == "Kir":
            t = "".join(LAT2CYR_HOMO.get(c, c) for c in t)
        else:
            t = "".join(CYR2LAT_HOMO.get(c, c) for c in t)
        out.append((t, s))
    return out


def A(tok):
    """Apostrof va qoʻshtirnoqni ajratish — 2-rasmdagi qarorlar daraxti."""
    ch = list(tok); res = []; i = 0
    isL = lambda c: c.isalpha() and c not in APOS
    while i < len(ch):
        c = ch[i]
        if c not in APOS:
            res.append(c); i += 1; continue
        left = res[-1] if res else ""
        right = ch[i + 1] if i + 1 < len(ch) else ""
        if left in ("o", "g"):
            res.append(OKINA)
            # keyingi belgi ham apostrof va undan keyin harf yoʻq -> yopuvchi qoʻshtirnoq
            if right in APOS and not (i + 2 < len(ch) and isL(ch[i + 2])):
                i += 2; continue
        elif left and isL(left) and right and isL(right):
            res.append(TUTUQ)
        # aks holda: qoʻshtirnoq — olib tashlanadi
        i += 1
    w = "".join(res)
    # o dan keyingi tutuq istisnolari
    cand = w.replace("o" + OKINA, "o" + TUTUQ)
    if cand in EXC_O_TUTUQ:
        w = cand
    return w


def Q(tokens):
    """Qoʻshtirnoqlarni gap darajasida juftlash (A bosqichining birinchi qismi).
    Token boshidagi apostrof belgisi (keyin harf) — ochuvchi qoʻshtirnoq. Ochilgan qoʻshtirnoq
    yopilmagan boʻlsa, token oxiridagi apostrof belgisi — yopuvchi qoʻshtirnoq. «ng» dan keyingi
    token oxiridagi belgi ham qoʻshtirnoq deb olinadi, agar u toʻgʻri ʻ (U+02BB) boʻlmasa:
    «ngʻ» bilan tugaydigan soʻzlar juda kam (tingʻ, vangʻ), «-ning’» kabi yopuvchi qoʻshtirnoq esa koʻp."""
    out, opened = [], False
    for t in tokens:
        if len(t) > 1 and t[0] in APOS and t[1].isalpha():
            t = t[1:]; opened = True
        if len(t) > 1 and t[-1] in APOS:
            if opened:
                t = t[:-1]; opened = False
            elif t[:-1].endswith("ng") and t[-1] != OKINA:
                t = t[:-1]
        out.append(t)
    return out


def cyr2lat(w):
    """Kirill → amaldagi lotin, kontekst qoidalari bilan (4.4-band)."""
    if w in EXC_CYR:
        return EXC_CYR[w]
    out = []
    for i, c in enumerate(w):
        prev = w[i - 1] if i else ""
        if c == "е":
            out.append("ye" if (i == 0 or prev in CYR_VOWELS or prev in "ъь") else "e")
        elif c == "ъ" and i + 1 < len(w) and w[i + 1] in "еёюя":
            out.append("")          # субъект → subyekt (ъ yotlangan unlidan oldin tushadi)
        elif c == "ц":
            out.append("ts" if (i > 0 and prev in CYR_VOWELS) else "s")
        else:
            out.append(C2L.get(c, c))
    return "".join(out)


L26_INV = [("ö", "o" + OKINA), ("ğ", "g" + OKINA), ("ş", "sh"), ("ç", "ch")]


def T(tok, s):
    if s == "Kir":
        return cyr2lat(tok)
    if s == "L26":
        tok = tok.replace("sh", "s" + TUTUQ + "h")   # yangi lotinda sh = s + h
        for a, b in L26_INV:
            tok = tok.replace(a, b)
    return tok


def PHI(tok):
    """Yangi lotinga kanonik oʻgirish; tutuq bilan ajratilgan s va h oʻzgarmaydi."""
    return (tok.replace("o" + OKINA, "ö").replace("g" + OKINA, "ğ")
               .replace("sh", "ş").replace("ch", "ç"))


def query_variants(text, stem=None):
    """Soʻrov uchun: gapda yozuvi aniqlanadigan token boʻlmasa, ikkala oʻqilish qaytariladi."""
    toks = TOKEN.findall(U(text))
    if any(script(t) not in (None,) for t in toks):
        return [normalize(text, stem)]
    res = []
    for s in ("Kir", "L95"):
        fixed = ["".join((LAT2CYR_HOMO if s == "Kir" else CYR2LAT_HOMO).get(c, c) for c in t) for t in toks]
        res.append([PHI(stem(T(A(t), s)) if stem else T(A(t), s)) for t in fixed])
    return res


def normalize(text, stem=None, trace=False):
    toks = TOKEN.findall(U(text))
    steps = []
    out = []
    for (t, s), raw in zip(H(Q(toks)), toks):
        a = A(t)
        tl = T(a, s)
        if stem:
            tl = stem(tl)
        f = PHI(tl)
        out.append(f)
        steps.append((raw, s, t, a, tl, f))
    return (out, steps) if trace else out


if __name__ == "__main__":
    tests = ["O‘qituvchi", "о'qituvchi", "ЎҚИТУВЧИ", "öqituvçi", "O`QITUVCHI",
             "‘togʻ’", "ma`no", "цех", "лицей", "ер", "акция", "Isʼhoq", "mo'jiza", "Шаҳар"]
    for x in tests:
        print(repr(x), "->", normalize(x))
    # minimal juftlar: birlashmasligi kerak
    for a, b in [("o'", "o"), ]:
        pass
    pairs = [("oʻt", "ot"), ("soʻz", "soz"), ("toʻr", "tor"), ("sheʼr", "sher"), ("ўт", "от")]
    for a, b in pairs:
        print(a, b, normalize(a) != normalize(b))
    # idempotentlik
    for x in tests:
        y = " ".join(normalize(x)); assert normalize(y) == normalize(x), x
    print("idempotent OK")
    print("ер юзи ->", normalize("ер юзи"), "| query 'ер' ->", query_variants("ер"))
