# -*- coding: utf-8 -*-
"""
4-maqola: BuxDU hujjatlari va real soʻrovlar boʻyicha qidiruvni baholash.

1) Indeks va baholash jadvalini tayyorlash (pooling):
    python tools/snca_buxdu.py  HUJJATLAR_PAPKASI          # (ixtiyoriy) SNCA ni shu fayllarda belgisiz oʻqitish -> snca_buxdu/
    python tools/qidiruv_baholash.py tayyorla  HUJJATLAR_PAPKASI  Sorovlar_jadvali.xlsx  [--model=snca_buxdu] [--alpha=0.5]
   Natija: qidiruv_indeks.json (boʻlimlar), qidiruv_runlar.json (har tizimning top-100 natijasi; baholashga top-20 yigʻiladi),
           Baholash.xlsx (baholovchilar uchun: har soʻrovga barcha tizimlar topgan boʻlimlar birlashmasi,
           tartibi aralashtirilgan, qaysi tizim topgani koʻrsatilmaydi).
2) Baholovchilar Baholash.xlsx dagi "Baho" ustunini 0/1/2 bilan toʻldiradi
   (0 — aloqasi yoʻq, 1 — qisman javob beradi, 2 — toʻliq javob beradi).
3) Hisoblash:
    python tools/qidiruv_baholash.py hisobla  Baholash_1.xlsx  [Baholash_2.xlsx]
   Natija: qidiruv_natijalar.json — nDCG@10, MRR, P@5, Recall@10 har tizim uchun, juft testlar,
           ikki baholovchi boʻlsa vaznli Cohen kappa.
Dense tizimlar uchun sentence-transformers va internet (Hugging Face) kerak; boʻlmasa faqat leksik tizimlar ishlaydi.
"""
import os, sys, json, random, hashlib, collections, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import uznorm as Z, uzstruct as S
from uzir import BM25, tok_raw, tok_norm, minmax, rrf
from openpyxl import Workbook, load_workbook
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.styles import Alignment, Font, PatternFill

W = [9.74, 2.96, 5.59, 2.60, 0.56, 5.35, -9.28, -1.88, -6.89, 2.98, 5.47, -2.45, 0.88]
MODEL = S.HeadingModel(w=W, b=0.43, tau=0.74)
DEPTH = 20   # yigʻish chuqurligi (4-maqola, 4.2-boʻlim)
DENSE = ("intfloat/multilingual-e5-base", "query: ", "passage: ")


def index_folder(folder):
    secs = []
    for root, _, files in os.walk(folder):
        for fn in sorted(files):
            p = os.path.join(root, fn); ext = fn.lower().rsplit(".", 1)[-1]
            if ext not in ("docx", "pdf"): continue
            try:
                blocks = S.parse_docx(p) if ext == "docx" else S.parse_pdf(p)
            except Exception as e:
                print("oʻqilmadi:", fn, e); continue
            if not blocks: continue
            F, body = S.features(blocks); levels = S.assign_levels(blocks, F, MODEL.predict(F), body)
            tree = S.build_tree(blocks, levels); doc = os.path.relpath(p, folder)
            pre = [i for i in tree["blocks"]]
            items = ([(("(kirish)",), pre)] if pre else []) + S.sections(tree)
            for path, idx in items:
                own = [i for i in idx if i not in levels]           # faqat shu boʻlimning oʻz matni
                text = " ".join(blocks[i]["text"] for i in own if blocks[i]["mono"] < .5)
                if len(text.split()) < 10: continue
                secs.append({"id": f"s{len(secs):05d}", "doc": doc, "path": " > ".join(path),
                             "heading": path[-1], "text": text})
    return secs


def read_queries(xlsx):
    ws = load_workbook(xlsx, data_only=True)["Soʻrovlar"]
    return [{"qid": r[0], "text": str(r[1]).strip(), "yozuv": r[2], "turi": r[3], "fan": r[4]}
            for r in ws.iter_rows(min_row=2, values_only=True) if r and r[1] and str(r[1]).strip()]


def tok_char(t):
    out = []
    for w in tok_norm(t):
        w2 = f"#{w}#"; out += [w2[i:i + n] for n in range(3, 6) for i in range(max(1, len(w2) - n + 1))]
    return out


def systems(secs, model_path=None, alpha=0.5):
    """R1–R5 maqoladagi tavsifga mos: R1 xom BM25 (boʻlim), R2 BM25+N′ (fayl), R3 S* (belgi 3–5-grammlari, λ=0.7),
    R4 dense (SNCA bilan moslashtirilgan model papkasi yoki multilingual-e5-small), R5 R3+R4 chiziqli birlashtirish (α)."""
    docs = sorted({s["doc"] for s in secs}); di = {d: i for i, d in enumerate(docs)}
    sd = np.array([di[s["doc"]] for s in secs])
    full = [s["heading"] + " " + s["text"] for s in secs]
    raw = BM25([tok_raw(t) for t in full])
    st = [tok_norm(t) for t in full]; at = [[] for _ in docs]
    for i, t in enumerate(st): at[sd[i]] += t
    art = BM25(at)
    sc = [tok_char(t) for t in full]; ac = [[] for _ in docs]
    for i, t in enumerate(sc): ac[sd[i]] += t
    bsc, bac = BM25(sc), BM25(ac)
    def S_star(q):
        qt = tok_char(q); return .7 * minmax(bsc.scores(qt)) + .3 * minmax(bac.scores(qt))[sd]
    sysd = {
        "R1 BM25 (normallashtirishsiz, boʻlim)": lambda q: raw.scores(tok_raw(q)),
        "R2 BM25+uznorm (fayl darajasi)": lambda q: art.scores(tok_norm(q))[sd] + 1e-6 * raw.scores(tok_raw(q)),
        "R3 S* (belgi n-grammlari, ierarxik)": S_star,
    }
    try:
        from sentence_transformers import SentenceTransformer
        name = model_path or "intfloat/multilingual-e5-small"
        m = SentenceTransformer(name)
        D = m.encode(["passage: " + canon_text(t) for t in full], batch_size=16, normalize_embeddings=True, show_progress_bar=True)
        enc = lambda q: m.encode(["query: " + canon_text(q)], normalize_embeddings=True)[0]
        sysd[f"R4 Dense ({'SNCA' if model_path else 'e5-small'})"] = lambda q: D @ enc(q)
        sysd["R5 Gibrid (R3 + R4, CC)"] = lambda q: alpha * minmax(D @ enc(q)) + (1 - alpha) * minmax(S_star(q))
    except Exception as e:
        print("Dense tizimlar oʻchirildi:", e)
    return sysd


def canon_text(t):
    u = Z.U(t); toks = Z.TOKEN.findall(u)
    conv = iter([Z.T(Z.A(w), s) for (w, s) in Z.H(Z.Q(toks))])
    return Z.TOKEN.sub(lambda m: next(conv), u)


def tayyorla(folder, qxlsx, model_path=None, alpha=0.5):
    secs = index_folder(folder); Q = read_queries(qxlsx)
    print(f"{len({s['doc'] for s in secs})} hujjat, {len(secs)} boʻlim, {len(Q)} soʻrov")
    json.dump(secs, open("qidiruv_indeks.json", "w", encoding="utf-8"), ensure_ascii=False)
    sysd = systems(secs, model_path, alpha); runs = {}
    for name, f in sysd.items():
        runs[name] = {q["qid"]: [int(i) for i in np.argsort(-f(q["text"]), kind="stable")[:100]] for q in Q}
    json.dump(runs, open("qidiruv_runlar.json", "w", encoding="utf-8"), ensure_ascii=False)
    wb = Workbook(); ws = wb.active; ws.title = "Baholash"
    ws.append(["Soʻrov ID", "Soʻrov", "Boʻlim ID", "Hujjat", "Boʻlim sarlavhasi", "Boʻlim matni (boshi)", "Baho (0/1/2)", "Izoh"])
    rng = random.Random(42); n = 0
    for q in Q:
        pool = sorted({i for r in runs.values() for i in r[q["qid"]][:DEPTH]}); rng.shuffle(pool)
        for i in pool:
            s = secs[i]; ws.append([q["qid"], q["text"], s["id"], s["doc"], s["path"], s["text"][:700], None, None]); n += 1
    dv = DataValidation(type="whole", operator="between", formula1="0", formula2="2", allow_blank=True)
    ws.add_data_validation(dv); dv.add(f"G2:G{n + 1}")
    for col, w in zip("ABCDEFGH", [10, 35, 9, 25, 30, 80, 10, 20]): ws.column_dimensions[col].width = w
    for row in ws.iter_rows(min_row=2):
        for c in row: c.alignment = Alignment(wrap_text=True, vertical="top")
        row[6].fill = PatternFill("solid", fgColor="FFF2CC")
    for c in ws[1]: c.font = Font(bold=True)
    ws.freeze_panes = "A2"
    yo = wb.create_sheet("Yoʻriqnoma")
    for line in ["Har bir qator: bitta soʻrov va tizimlar topgan bitta boʻlim.",
                 "Baho: 2 — boʻlim soʻrovga toʻliq javob beradi; 1 — qisman javob beradi yoki kerakli mavzuga yaqin;",
                 "0 — aloqasi yoʻq. Qaysi tizim topgani koʻrsatilmagan, qatorlar aralashtirilgan.",
                 "Har bir soʻrovni oʻqib, uni yozgan oʻqituvchi nimani izlagan boʻlsa, shuni hisobga oling.",
                 "Ikkinchi baholovchi shu faylning nusxasini mustaqil (birinchisining baholarini koʻrmasdan) toʻldiradi."]:
        yo.append([line])
    wb.save("Baholash.xlsx")
    print(f"Baholash.xlsx: {n} qator (oʻrtacha {n / max(1, len(Q)):.1f} ta boʻlim har soʻrovga)")


def read_judgments(x):
    ws = load_workbook(x, data_only=True)["Baholash"]; J = collections.defaultdict(dict); empty = 0
    for r in ws.iter_rows(min_row=2, values_only=True):
        if not r or r[0] is None: continue
        if r[6] is None or str(r[6]).strip() == "": empty += 1; continue
        J[r[0]][int(str(r[2])[1:])] = int(r[6])
    return J, empty


def metrics(rank, rel):
    g = [rel.get(i, 0) for i in rank[:10]]                       # foyda = baho (0, 1, 2)
    dcg = sum(x / np.log2(k + 2) for k, x in enumerate(g))
    ideal = sorted(rel.values(), reverse=True)[:10]
    idcg = sum(x / np.log2(k + 2) for k, x in enumerate(ideal))
    first = next((k for k, i in enumerate(rank) if rel.get(i, 0) >= 1), None)
    nrel = sum(1 for v in rel.values() if v >= 1)
    return {"nDCG@10": dcg / idcg if idcg else 0, "MRR": 1 / (first + 1) if first is not None else 0,
            "P@5": sum(1 for i in rank[:5] if rel.get(i, 0) >= 1) / 5,
            "R@10": sum(1 for i in rank[:10] if rel.get(i, 0) >= 1) / nrel if nrel else 0}


def perm_test(a, b, n=10000):
    d = np.array(a) - np.array(b); r = np.random.RandomState(0); s = r.choice([-1, 1], size=(n, len(d)))
    return float(((np.abs((s * d).mean(1)) >= abs(d.mean()) - 1e-12).sum() + 1) / (n + 1))


def wkappa(a, b, k=3):
    O = np.zeros((k, k))
    for x, y in zip(a, b): O[x, y] += 1
    W_ = np.array([[abs(i - j) / (k - 1) for j in range(k)] for i in range(k)])   # chiziqli vaznlar
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return float(1 - (W_ * O).sum() / (W_ * E).sum())


def hisobla(x1, x2=None):
    runs = json.load(open("qidiruv_runlar.json", encoding="utf-8"))
    J, e1 = read_judgments(x1); out = {"bosh_baholar_1": e1}
    if x2:
        J2, e2 = read_judgments(x2); a, b = [], []
        for q in J:
            for i in J[q]:
                if i in J2.get(q, {}): a.append(J[q][i]); b.append(J2[q][i])
        out["kappa_chiziqli_vaznli"] = round(wkappa(a, b), 3); out["kappa_juftlar"] = len(a)
        r = np.random.RandomState(1); a_, b_ = np.array(a), np.array(b); ks = []
        for _ in range(2000):
            ix = r.randint(0, len(a_), len(a_)); ks.append(wkappa(a_[ix], b_[ix]))
        out["kappa_95CI"] = [round(float(np.percentile(ks, 2.5)), 3), round(float(np.percentile(ks, 97.5)), 3)]
        out["kelishuv_jadvali"] = {f"{x}-{y}": int(sum(1 for p, q_ in zip(a, b) if p == x and q_ == y)) for x in range(3) for y in range(3)}
        out["asl_baholar"] = {"baholovchi_1": {str(q): J[q] for q in J}, "baholovchi_2": {str(q): J2[q] for q in J2}}
        out["asl_baholar"] = json.loads(json.dumps(out["asl_baholar"]))
        for q in J:  # yakuniy baho: oldindan belgilangan qoida — ikki bahodan pastrogʻi
            for i in J[q]:
                if i in J2.get(q, {}): J[q][i] = min(J[q][i], J2[q][i])
    qids = [q for q in J if any(v >= 1 for v in J[q].values())]
    out["soʻrovlar"] = len(J); out["relevant_boʻlimi_bor_soʻrovlar"] = len(qids)
    per = {}
    for name, r in runs.items():
        per[name] = {m: [metrics(r[q], J[q])[m] for q in qids] for m in ["nDCG@10", "MRR", "P@5", "R@10"]}
        out[name] = {m: round(100 * float(np.mean(v)), 1) for m, v in per[name].items()}
    out["baholangan_qamrov_top10_%"] = {name: round(100 * float(np.mean([sum(1 for i in r[q][:10] if i in J[q]) / 10 for q in qids])), 1) for name, r in runs.items()}
    loo = {}
    for name in runs:   # bitta tizimni yigʻishdan chiqarish: faqat shu tizim topgan boʻlimlar baholanmagan deb sanaladi
        others = {q: {i for n2, r2 in runs.items() if n2 != name for i in r2[q][:DEPTH]} for q in qids}
        Jl = {q: {i: v for i, v in J[q].items() if i in others[q]} for q in qids}
        loo[name] = {m: round(100 * float(np.mean([metrics(runs[name][q], Jl[q])[m] for q in qids])), 1) for m in ["nDCG@10", "MRR"]}
    out["bittasini_chiqarib_yigʻish"] = loo
    names = list(runs); out["p_qiymatlar (nDCG@10)"] = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            out["p_qiymatlar (nDCG@10)"][f"{names[j]} vs {names[i]}"] = round(perm_test(per[names[j]]["nDCG@10"], per[names[i]]["nDCG@10"]), 4)
    json.dump(out, open("qidiruv_natijalar.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "tayyorla":
        mp = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--model=")), None)
        al = float(next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--alpha=")), 0.5))
        tayyorla(sys.argv[2], sys.argv[3], mp, al)
    elif len(sys.argv) >= 3 and sys.argv[1] == "hisobla": hisobla(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
    else: print(__doc__)
