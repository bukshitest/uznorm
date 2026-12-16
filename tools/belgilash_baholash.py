# -*- coding: utf-8 -*-
"""
Toʻldirilgan belgilash jadvali asosida algoritmni real hujjatlarda baholash.

Ishlatish:
    python tools/belgilash_baholash.py  <hujjatlar_papkasi>  belgilash.xlsx  [ikkinchi_belgilovchi.xlsx]

Hisoblanadi: uzstruct (S4) va bazaviy usullar (B2 shrift, B3 qalin+qisqa, B4 pymupdf4llm — PDF uchun)
boʻyicha sarlavhalarni aniqlash P/R/F1 va daraja aniqligi; formatlar boʻyicha; bootstrap 95% IO.
Ikkinchi belgilovchi jadvali berilsa, umumiy fayllarda Cohen kappa (sarlavha/emas va daraja) hisoblanadi.
Natija: ekranga va real_natijalar.json fayliga.
"""
import os, sys, re, json, random, hashlib, collections
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import uzstruct as S
from openpyxl import load_workbook

W = [9.74, 2.96, 5.59, 2.60, 0.56, 5.35, -9.28, -1.88, -6.89, 2.98, 5.47, -2.45, 0.88]
MODEL = S.HeadingModel(w=W, b=0.43, tau=0.74)          # results/results3.json dagi oʻqitilgan model


def read_labels(xlsx):
    wb = load_workbook(xlsx, data_only=True); ws = wb["Belgilash"]
    lab = collections.defaultdict(dict); empty = 0
    for r in ws.iter_rows(min_row=2, values_only=True):
        if not r or r[0] is None: continue
        f, i, lv = r[0], int(r[1]), r[4]
        if lv is None or str(lv).strip() == "":
            empty += 1; lv = 0
        lab[f][i] = int(lv)
    hashes = {}
    if "Fayllar" in wb.sheetnames:
        for r in wb["Fayllar"].iter_rows(min_row=2, values_only=True):
            if r and r[0]: hashes[r[0]] = r[4]
    return lab, empty, hashes


def rank_levels(blocks, idx, body):
    sizes = sorted({round(blocks[i]["size"] or body) for i in idx}, reverse=True)
    return {i: sizes.index(round(blocks[i]["size"] or body)) + 1 for i in idx}


def methods(path, blocks):
    F, body = S.features(blocks)
    out = {}
    is_h = MODEL.predict(F); out["S4"] = S.assign_levels(blocks, F, is_h, body)
    out["B2 shrift"] = rank_levels(blocks, [i for i, b in enumerate(blocks) if (b["size"] or body) >= body + 1 and b["mono"] < .5], body)
    out["B3 qalin+qisqa"] = rank_levels(blocks, [i for i, b in enumerate(blocks) if b["bold"] >= .5 and len(b["text"].split()) <= 15
                                                 and not b["text"].rstrip().endswith(".") and b["mono"] < .5], body)
    return out


def score(gold, pred):
    tp = sum(1 for i in pred if gold.get(i, 0) > 0); fp = len(pred) - tp
    fn = sum(1 for i, L in gold.items() if L > 0 and i not in pred)
    lv = sum(1 for i, L in pred.items() if gold.get(i, 0) > 0 and gold[i] == L)
    return [tp, fp, fn, lv]


def prf(a):
    tp, fp, fn, lv = a
    p = tp / (tp + fp) if tp + fp else 0; r = tp / (tp + fn) if tp + fn else 0
    f = 2 * p * r / (p + r) if p + r else 0
    return {"P": round(100 * p, 1), "R": round(100 * r, 1), "F1": round(100 * f, 1),
            "daraja": round(100 * lv / tp, 1) if tp else 0, "tp": tp, "fp": fp, "fn": fn}


def kappa(a, b):
    n = len(a)
    if not n: return None
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = collections.Counter(a), collections.Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / n / n
    return round((po - pe) / (1 - pe), 3) if pe < 1 else 1.0


def p4l_score(path, blocks, gold):
    """pymupdf4llm sarlavhalarini bloklarga matn boʻyicha moslash."""
    import pymupdf4llm, difflib
    md = pymupdf4llm.to_markdown(path, show_progress=False)
    key = lambda t: re.sub(r"[\W_]+", "", t).lower()
    hs = [(re.sub(r"[*_`]", "", m.group(2)).strip(), len(m.group(1)))
          for m in (re.match(r"^(#{1,6})\s+(.*)", l) for l in md.splitlines()) if m]
    bk = [key(b["text"]) for b in blocks]; pred = {}
    for t, L in hs:
        k = key(t)
        for i, x in enumerate(bk):
            if i not in pred and k and (k == x or (len(k) > 8 and difflib.SequenceMatcher(None, k, x).ratio() > .92)):
                pred[i] = L; break
    return pred


def main(folder, xlsx, xlsx2=None):
    lab, empty, hashes = read_labels(xlsx)
    random.seed(2026)
    per = collections.defaultdict(list); fmt_acc = collections.defaultdict(lambda: [0, 0, 0, 0])
    warn = []
    for rel, gold in sorted(lab.items()):
        path = os.path.join(folder, rel)
        if not os.path.exists(path): warn.append(f"topilmadi: {rel}"); continue
        if rel in hashes and hashlib.md5(open(path, "rb").read()).hexdigest()[:10] != hashes[rel]:
            warn.append(f"fayl oʻzgargan (belgilashdan keyin): {rel}")
        blocks = S.parse_pdf(path) if rel.lower().endswith(".pdf") else S.parse_docx(path)
        fmt = "PDF" if rel.lower().endswith(".pdf") else "DOCX"
        for name, pred in methods(path, blocks).items():
            s = score(gold, pred); per[name].append(s)
            fmt_acc[(name, fmt)] = [x + y for x, y in zip(fmt_acc[(name, fmt)], s)]
        if fmt == "PDF":
            try:
                s = score(gold, p4l_score(path, blocks, gold)); per["B4 pymupdf4llm"].append(s)
                fmt_acc[("B4 pymupdf4llm", fmt)] = [x + y for x, y in zip(fmt_acc[("B4 pymupdf4llm", fmt)], s)]
            except Exception as e:
                warn.append(f"pymupdf4llm: {rel}: {e}")
    R = {"fayllar": len(lab), "bosh_qolgan_kataklar": empty,
         "oltin_sarlavhalar": sum(1 for g in lab.values() for L in g.values() if L > 0),
         "daraja_taqsimoti": dict(collections.Counter(L for g in lab.values() for L in g.values() if L > 0)),
         "umumiy": {m: prf([sum(x[k] for x in v) for k in range(4)]) for m, v in per.items()},
         "format_boʻyicha": {f"{m}/{f}": prf(a) for (m, f), a in fmt_acc.items()}}

    def boot(a, b, B=1000):
        n = len(a); ds = []
        f1 = lambda rows: prf([sum(r[k] for r in rows) for k in range(4)])["F1"]
        for _ in range(B):
            idx = [random.randrange(n) for _ in range(n)]
            ds.append(f1([a[i] for i in idx]) - f1([b[i] for i in idx]))
        ds.sort(); return [round(ds[int(.025 * B)], 1), round(ds[int(.975 * B) - 1], 1)]
    if len(per["S4"]) >= 5:
        R["bootstrap_F1_farqi_S4"] = {m: boot(per["S4"], per[m]) for m in ["B2 shrift", "B3 qalin+qisqa"]}
    if xlsx2:
        lab2, _, _ = read_labels(xlsx2); a1, a2, b1, b2 = [], [], [], []
        for f in set(lab) & set(lab2):
            for i in set(lab[f]) & set(lab2[f]):
                a1.append(int(lab[f][i] > 0)); a2.append(int(lab2[f][i] > 0))
                if lab[f][i] > 0 and lab2[f][i] > 0: b1.append(lab[f][i]); b2.append(lab2[f][i])
        R["kelishuv"] = {"umumiy_fayllar": len(set(lab) & set(lab2)), "bloklar": len(a1),
                         "kappa_sarlavha": kappa(a1, a2), "kappa_daraja": kappa(b1, b2)}
    R["ogohlantirishlar"] = warn
    json.dump(R, open("real_natijalar.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"Fayllar: {R['fayllar']}, oltin sarlavhalar: {R['oltin_sarlavhalar']}, boʻsh kataklar (0 deb olindi): {empty}")
    print(f"{'Usul':<18}{'P':>7}{'R':>7}{'F1':>7}{'Daraja':>9}")
    for m, v in R["umumiy"].items():
        print(f"{m:<18}{v['P']:>7}{v['R']:>7}{v['F1']:>7}{v['daraja']:>9}")
    if warn: print("Ogohlantirishlar:", *warn, sep="\n  ")
    print("Toʻliq natija: real_natijalar.json")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(__doc__); sys.exit(1)
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
