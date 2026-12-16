# -*- coding: utf-8 -*-
"""Oltin hujjatlarni uch yozuv × uch format koʻrinishida yaratish.
Yozuvlar: L95 (manba), Kir va L26 (lotin-kirill 1.2.0 bilan oʻgirilgan).
Formatlar: docxS — Word sarlavha uslublari bilan; docxP — uslubsiz, sarlavhalar qoʻlda bezatilgan;
pdf — docxP dan LibreOffice orqali. Bezash sxemasi har bir hujjat uchun tasodifiy (seed = 2026)."""
import os, json, glob, random, subprocess
from docx import Document
from docx.shared import Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn

G = "data/corpus/gold"; OUT = "data/corpus"
LK = "data/lk"

def lk(texts, to):
    js = ("import {createTransliterator} from 'lotin-kirill';const t=createTransliterator();"
          "const fs=await import('fs');const a=JSON.parse(fs.readFileSync(0,'utf8'));"
          f"process.stdout.write(JSON.stringify(a.map(w=>t.transliterate(w,{{from:'latin1995',to:'{to}'}}))));")
    r = subprocess.run(["node", "--input-type=module", "-e", js], input=json.dumps(texts),
                       capture_output=True, text=True, cwd=LK)
    return json.loads(r.stdout)

WORDS = {"L95": ("BOB", "mavzu"), "Kir": ("БОБ", "мавзу"), "L26": ("BOB", "mavzu")}

def scheme(rng):
    """Bezash sxemasi. Muallif darajalarni koʻrinishda farqlaydi (oʻlcham, markaz, bosh harf yoki kursiv),
    lekin alohida sarlavhalarda nomuvofiqlik boʻladi (noise)."""
    body = rng.choice([12, 14])
    size = {1: body + rng.choice([4, 2]), 2: body + rng.choice([2, 1, 0]), 3: body + rng.choice([1, 0]), 4: body}
    size[3] = min(size[3], size[2]); size[2] = min(size[2], size[1])
    sc = {"body": body, "size": size, "caps1": rng.random() < .5,
          "center": {1: rng.random() < .7, 2: rng.random() < .3},
          "num": rng.choice(["none", "dec", "words"]), "h4italic": rng.random() < .5,
          "boldbait": rng.random() < .6, "space": rng.choice([6, 12])}
    if size[1] == size[2] and not sc["caps1"]: sc["caps1"] = True
    if size[2] == size[3]: sc["center"][2] = True
    if size[3] == size[4]: sc["h4italic"] = True
    sc["noise"] = {"nobold": .15, "dot": .10, "jitter": .10, "bait": .5}
    return sc

def numbering(blocks, kind, script):
    if kind == "none": return blocks
    c = [0, 0, 0, 0, 0]; out = []
    for b in blocks:
        b = dict(b)
        if b["type"] == "h":
            L = b["level"]; c[L] += 1
            for k in range(L + 1, 5): c[k] = 0
            if kind == "dec" and L >= 2:
                b["text"] = ".".join(str(c[k]) for k in range(2, L + 1)) + ". " + b["text"]
            if kind == "words":
                bob, mav = WORDS[script]
                if L == 2: b["text"] = f"{c[2]}-{mav}. " + b["text"]
                elif L in (3, 4): b["text"] = ".".join(str(c[k]) for k in range(2, L + 1)) + ". " + b["text"]
        out.append(b)
    return out

def write_docx(blocks, sc, styled, path, seed="x"):
    rng = random.Random(seed)
    d = Document()
    st = d.styles["Normal"]; st.font.name = "Times New Roman"; st.font.size = Pt(sc["body"])
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    for L in range(1, 5):
        hs = d.styles[f"Heading {L}"]; hs.font.name = "Times New Roman"; hs.font.size = Pt(sc["size"][L])
        hs.font.color.rgb = None; hs.font.bold = True; hs.font.italic = False
    for b in blocks:
        if b["type"] == "h":
            L = b["level"]; text = b["text"].upper() if (L == 1 and sc["caps1"]) else b["text"]
            nz = sc["noise"]
            if L > 1 and rng.random() < nz["dot"]: text = text.rstrip(".") + "."
            size = sc["size"][L]
            if L > 1 and rng.random() < nz["jitter"]: size = max(sc["body"], size + rng.choice([-1, 1]))
            p = d.add_paragraph(style=f"Heading {L}" if styled else None)
            r = p.add_run(text); r.font.size = Pt(size); r.font.name = "Times New Roman"
            r.bold = not (L == 4 and sc["h4italic"]) and not (L > 1 and rng.random() < nz["nobold"])
            r.italic = (L == 4 and sc["h4italic"])
            if sc["center"].get(L): p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(sc["space"]); p.paragraph_format.space_after = Pt(6)
        elif b["type"] == "code":
            p = d.add_paragraph(); r = p.add_run(b["text"]); r.font.name = "Courier New"; r.font.size = Pt(10)
        else:
            p = d.add_paragraph(("– " if b["type"] == "li" else "") + b["text"])
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            if sc["boldbait"] and b["type"] == "p" and len(b["text"].split()) <= 8 and \
                    (b["text"].endswith(":") or rng.random() < sc["noise"]["bait"]):
                for r in p.runs: r.bold = True
    d.save(path)

def main():
    files = sorted(glob.glob(G + "/*.json"))
    for script in ["L95", "Kir", "L26"]:
        for fmt in ["docxS", "docxP", "pdf"]: os.makedirs(f"{OUT}/{script}/{fmt}", exist_ok=True)
        os.makedirs(f"{OUT}/{script}/gold", exist_ok=True)
    for f in files:
        doc = json.load(open(f, encoding="utf-8")); rng = random.Random(doc["id"] + "2026")
        sc = scheme(rng)
        texts = [b["text"] for b in doc["blocks"] if b["type"] != "code"]
        conv = {"L95": texts, "Kir": lk(texts, "cyrillic"), "L26": lk(texts, "latin2026")}
        for script, tt in conv.items():
            it = iter(tt); blocks = []
            for b in doc["blocks"]:
                nb = dict(b)
                if b["type"] != "code": nb["text"] = next(it)
                blocks.append(nb)
            blocks = numbering(blocks, sc["num"], script)
            json.dump({"id": doc["id"], "script": script, "scheme": sc, "blocks": blocks},
                      open(f"{OUT}/{script}/gold/{doc['id']}.json", "w", encoding="utf-8"), ensure_ascii=False)
            write_docx(blocks, sc, True, f"{OUT}/{script}/docxS/{doc['id']}.docx", seed=doc["id"])
            write_docx(blocks, sc, False, f"{OUT}/{script}/docxP/{doc['id']}.docx", seed=doc["id"])
        print(doc["id"], sc["num"], flush=True)
    for script in ["L95", "Kir", "L26"]:
        subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", f"{OUT}/{script}/pdf"]
                       + sorted(glob.glob(f"{OUT}/{script}/docxP/*.docx")), capture_output=True)
        print(script, "pdf:", len(glob.glob(f"{OUT}/{script}/pdf/*.pdf")), flush=True)

if __name__ == "__main__":
    main()
