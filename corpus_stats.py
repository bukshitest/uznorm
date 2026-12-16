# -*- coding: utf-8 -*-
"""
BuxDU Moodle korpusi uchun 3-jadvaldagi «Ulush, %» ustunini va korpus tavsifini hisoblaydi.

Ishlatish:
    python corpus_stats.py  <hujjatlar_papkasi>

Qoʻllab-quvvatlanadigan fayllar: .txt, .docx, .pdf (pdftotext kerak), .html/.htm.
uznorm.py shu papkada boʻlishi kerak. Natija ekranga va corpus_stats.json fayliga yoziladi.
"""
import sys, os, re, json, subprocess, unicodedata, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import uznorm as Z

APOS = "'`‘’ʻʼ"
NONSTD = "'`‘’"                    # imlo qoidasidan tashqari belgilar
INVIS = "­​‌‍⁠﻿"
CYR = re.compile("[Ѐ-ӿ]"); LAT = re.compile("[A-Za-z]")
TOKEN = re.compile(r"[\w" + re.escape(APOS + INVIS) + r"]+", re.UNICODE)


def read(path):
    ext = path.lower().rsplit(".", 1)[-1]
    try:
        if ext == "txt":
            return open(path, encoding="utf-8", errors="ignore").read()
        if ext == "docx":
            import docx
            d = docx.Document(path)
            parts = [p.text for p in d.paragraphs]
            for t in d.tables:
                for row in t.rows:
                    for c in row.cells: parts.append(c.text)
            return "\n".join(parts)
        if ext == "pdf":
            return subprocess.run(["pdftotext", "-layout", path, "-"], capture_output=True, text=True).stdout
        if ext in ("html", "htm"):
            return re.sub(r"<[^>]+>", " ", open(path, encoding="utf-8", errors="ignore").read())
    except Exception as e:
        print("oʻqib boʻlmadi:", path, e)
    return None


def main(folder):
    C = collections.Counter(); ap = collections.Counter(); docs = collections.Counter()
    vocab = set(); n_files = 0
    for root, _, files in os.walk(folder):
        for f in files:
            text = read(os.path.join(root, f))
            if not text: continue
            n_files += 1
            text = unicodedata.normalize("NFC", text)
            toks = [t for t in TOKEN.findall(text) if not t.isdigit()]
            if not toks: continue
            sc = collections.Counter()
            for t in toks:
                C["token"] += 1; vocab.add(t.lower())
                s = Z.script(Z.U(t).strip(APOS))
                sc[s] += 1
                hasC, hasL = bool(CYR.search(t)), bool(LAT.search(t))
                if hasC and hasL: C["M4"] += 1                                   # aralash harflar
                if s in ("Kir", "L26"): C["M1"] += 1                             # amaldagi lotindan boshqa yozuv
                inner = t[1:-1] if len(t) > 2 else ""
                if any(ch in NONSTD for ch in inner): C["M2"] += 1               # soʻz ichida nostandart apostrof
                if t[0] in APOS or t[-1] in APOS: C["M3"] += 1                   # chetida apostrof/qoʻshtirnoq
                if hasC and re.search("[ецЕЦ]", t): C["M5"] += 1                 # kontekstga bogʻliq harf
                if any(ch in INVIS for ch in t): C["M6"] += 1                    # koʻrinmas belgi
                for ch in t:
                    if ch in APOS: ap["U+%04X" % ord(ch)] += 1
            kir = sc["Kir"]; lat = sc["L95"] + sc["L95?"] + sc["L26"]; tot = kir + lat or 1
            if min(kir, lat) / tot >= 0.05: docs["aralash"] += 1
            elif kir > lat: docs["kirill"] += 1
            elif sc["L26"] > sc["L95"]: docs["yangi lotin"] += 1
            else: docs["amaldagi lotin"] += 1
    n = C["token"] or 1
    R = {"fayllar": n_files, "hujjatlar_yozuv_boʻyicha": dict(docs), "tokenlar": C["token"], "turli_shakllar": len(vocab),
         "ulush_%": {m: round(100 * C[m] / n, 2) for m in ["M1", "M2", "M3", "M4", "M5", "M6"]},
         "apostrof_belgilari_%": {k: round(100 * v / (sum(ap.values()) or 1), 1) for k, v in ap.most_common()}}
    print(json.dumps(R, ensure_ascii=False, indent=1))
    json.dump(R, open("corpus_stats.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n3-jadval «Ulush, %» ustuni (tokenlar ichida):")
    names = {"M1": "uch xil yozuv (kirill yoki yangi lotin)", "M2": "soʻz ichida nostandart apostrof",
             "M3": "token chetida apostrof/qoʻshtirnoq", "M4": "kirill va lotin harflari aralash",
             "M5": "kirillda е yoki ц", "M6": "koʻrinmas belgi"}
    for m, v in R["ulush_%"].items(): print(f"  {m}: {v:>6} %  — {names[m]}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__); sys.exit(1)
    main(sys.argv[1])
