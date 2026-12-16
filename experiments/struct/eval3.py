# -*- coding: utf-8 -*-
"""3-maqola tajribalari: sarlavhalarni aniqlash, darajalash va metamaʼlumot (seed = 2026)."""
import os, re, json, glob, time, random, difflib, collections
import sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import uzstruct as S

C = "data/corpus"; SCRIPTS = ["L95", "Kir", "L26"]; FORMATS = ["docxS", "docxP", "pdf"]
random.seed(2026)
ids = sorted(os.path.basename(f)[:-5] for f in glob.glob(C + "/L95/gold/*.json"))
DEV = set(ids[::3]); TEST = [i for i in ids if i not in DEV]

def key(t): return re.sub(r"[\W_]+", "", S.canon(t)).lower()

# ---------------------------------------------------------------- yuklash va belgilash
DATA = {}
t0 = time.perf_counter(); nblocks = 0
for sc in SCRIPTS:
    for fm in FORMATS:
        for i in ids:
            gold = json.load(open(f"{C}/{sc}/gold/{i}.json", encoding="utf-8"))
            caps1 = gold["scheme"]["caps1"]
            gh = [(b["text"], b["level"]) for b in gold["blocks"] if b["type"] == "h"]
            path = f"{C}/{sc}/{fm}/{i}." + ("pdf" if fm == "pdf" else "docx")
            blocks = S.parse_pdf(path) if fm == "pdf" else S.parse_docx(path)
            nblocks += len(blocks)
            gk = [key(t) for t, _ in gh]; lab = [0] * len(blocks); glev = [0] * len(blocks); j = 0
            for bi, b in enumerate(blocks):
                k = key(b["text"])
                for jj in range(j, min(j + 6, len(gk))):
                    if k and (k == gk[jj] or (len(k) > 8 and difflib.SequenceMatcher(None, k, gk[jj]).ratio() > .92)):
                        lab[bi] = 1; glev[bi] = gh[jj][1]; j = jj + 1; break
            DATA[(sc, fm, i)] = {"blocks": blocks, "lab": lab, "glev": glev, "ngold": len(gh),
                                 "matched": sum(lab), "title": gh[0][0]}
print("tahlil:", nblocks, "blok", round(time.perf_counter() - t0, 1), "s", flush=True)
match_rate = {fm: round(100 * sum(DATA[(s, fm, i)]["matched"] for s in SCRIPTS for i in ids) /
                        sum(DATA[(s, fm, i)]["ngold"] for s in SCRIPTS for i in ids), 2) for fm in FORMATS}
print("oltin sarlavhalar topilishi:", match_rate)

# ---------------------------------------------------------------- belgilar
FEAT = {}
for variant, kw in [("full", dict()), ("noN", dict(use_norm=False))]:
    for k, d in DATA.items():
        FEAT[(variant,) + k] = S.features(d["blocks"], **kw)

def train(variant, drop=()):
    X, y = [], []
    for k, d in DATA.items():
        if k[2] not in DEV: continue
        F, _ = FEAT[(variant,) + k]
        for x, l in zip(F, d["lab"]):
            X.append([0 if j in drop else v for j, v in enumerate(x)]); y.append(l)
    m = S.HeadingModel().fit(X, y)
    # τ chegarasi dev toʻplamida F1 ni maksimallashtirish orqali tanlanadi
    ps = [m.prob(x) for x in X]; best = (0, .5)
    for tau in [k / 100 for k in range(30, 96, 2)]:
        tp = sum(1 for p, l in zip(ps, y) if p >= tau and l); fp = sum(1 for p, l in zip(ps, y) if p >= tau and not l)
        fn = sum(y) - tp; f = 2 * tp / (2 * tp + fp + fn) if tp else 0
        if f > best[0]: best = (f, tau)
    m.tau = best[1]; return m

MODELS = {"S4": train("full"), "S4−N′": train("noN"), "S4−uslub": train("full", drop=(10,)),
          "S4−raqam/kalit": train("full", drop=(5, 9))}

# ---------------------------------------------------------------- usullar
def m_style(d, F, body):
    lv = {}
    for i, b in enumerate(d["blocks"]):
        m = re.match(r"heading\s*(\d)", b["style"].lower())
        if m: lv[i] = int(m.group(1))
    return lv
def rank_levels(d, idx, body):
    sizes = sorted({round(d["blocks"][i]["size"] or body) for i in idx}, reverse=True)
    return {i: sizes.index(round(d["blocks"][i]["size"] or body)) + 1 for i in idx}
def m_size(d, F, body):
    idx = [i for i, b in enumerate(d["blocks"]) if (b["size"] or body) >= body + 1 and b["mono"] < .5]
    return rank_levels(d, idx, body)
def m_bold(d, F, body):
    idx = [i for i, b in enumerate(d["blocks"]) if b["bold"] >= .5 and len(b["text"].split()) <= 15
           and not b["text"].rstrip().endswith(".") and b["mono"] < .5]
    return rank_levels(d, idx, body)
def m_model(name, variant="full", drop=()):
    def f(d, F, body):
        X = [[0 if j in drop else v for j, v in enumerate(x)] for x in F]
        ish = MODELS[name].predict(X)
        return S.assign_levels(d["blocks"], F, ish, body)
    return f
METHODS = [("B1 uslub", m_style), ("B2 shrift", m_size), ("B3 qalin+qisqa", m_bold),
           ("S4", m_model("S4")), ("S4−N′", m_model("S4−N′", "noN")), ("S4−uslub", m_model("S4−uslub", drop=(10,))),
           ("S4−raqam/kalit", m_model("S4−raqam/kalit", drop=(5, 9)))]

# pymupdf4llm (faqat PDF)
def m_p4l(sc, i):
    import pymupdf4llm
    md = pymupdf4llm.to_markdown(f"{C}/{sc}/pdf/{i}.pdf", show_progress=False)
    hs = []
    for line in md.splitlines():
        m = re.match(r"^(#{1,6})\s+(.*)", line)
        if m: hs.append((re.sub(r"[*_`]", "", m.group(2)).strip(), len(m.group(1))))
    return hs

def score(d, pred):
    tp = sum(1 for i in pred if d["lab"][i]); fp = len(pred) - tp; fn = d["ngold"] - tp
    lv = sum(1 for i, L in pred.items() if d["lab"][i] and L == d["glev"][i])
    return tp, fp, fn, lv

def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0; r = tp / (tp + fn) if tp + fn else 0
    return round(100 * p, 1), round(100 * r, 1), round(100 * (2 * p * r / (p + r) if p + r else 0), 1)

R = {"corpus": {"docs": len(ids), "dev": len(DEV), "test": len(TEST), "blocks": nblocks, "match_rate": match_rate}}
R["weights"] = dict(zip(S.FEATURE_NAMES, [round(w, 2) for w in MODELS["S4"].w])); R["bias"] = round(MODELS["S4"].b, 2); R["tau"] = {k: m.tau for k, m in MODELS.items()}
TAB = {}; PERDOC = collections.defaultdict(list)
t_ours = 0.0; n_ours = 0
for name, fn in METHODS:
    for sc in SCRIPTS:
        for fm in FORMATS:
            acc = [0, 0, 0, 0]
            for i in TEST:
                d = DATA[(sc, fm, i)]; variant = "noN" if name == "S4−N′" else "full"
                F, body = FEAT[(variant, sc, fm, i)]
                t1 = time.perf_counter(); pred = fn(d, F, body)
                if name == "S4": t_ours += time.perf_counter() - t1; n_ours += len(d["blocks"])
                s = score(d, pred); acc = [a + b for a, b in zip(acc, s)]
                PERDOC[name].append(s)
            TAB[(name, sc, fm)] = acc
    print(name, "tayyor", flush=True)

# pymupdf4llm
for sc in SCRIPTS:
    acc = [0, 0, 0, 0]
    for i in TEST:
        d = DATA[(sc, "pdf", i)]
        gh = [(b["text"], b["level"]) for b in json.load(open(f"{C}/{sc}/gold/{i}.json", encoding="utf-8"))["blocks"] if b["type"] == "h"]
        gk = [key(t) for t, _ in gh]; used = set(); tp = lvc = 0
        ph = m_p4l(sc, i)
        for t, L in ph:
            k = key(t)
            for jj, g in enumerate(gk):
                if jj not in used and k and (k == g or (len(k) > 8 and difflib.SequenceMatcher(None, k, g).ratio() > .92)):
                    used.add(jj); tp += 1; lvc += (L == gh[jj][1]); break
        s = (tp, len(ph) - tp, len(gh) - tp, lvc); acc = [a + b for a, b in zip(acc, s)]
        PERDOC["B4 pymupdf4llm"].append(s)
    TAB[("B4 pymupdf4llm", sc, "pdf")] = acc
print("pymupdf4llm tayyor", flush=True)

def agg(name, scs=SCRIPTS, fms=FORMATS):
    a = [0, 0, 0, 0]
    for sc in scs:
        for fm in fms:
            if (name, sc, fm) in TAB: a = [x + y for x, y in zip(a, TAB[(name, sc, fm)])]
    P, Rr, F1 = prf(*a[:3]); lvl = round(100 * a[3] / a[0], 1) if a[0] else 0
    return {"P": P, "R": Rr, "F1": F1, "level_acc": lvl, "tp": a[0], "fp": a[1], "fn": a[2]}

NAMES = [n for n, _ in METHODS] + ["B4 pymupdf4llm"]
R["by_format"] = {n: {fm: agg(n, fms=[fm]) for fm in FORMATS} for n in NAMES}
R["by_script"] = {n: {sc: agg(n, scs=[sc]) for sc in SCRIPTS} for n in NAMES}
R["by_script_format"] = {n: {f"{sc}/{fm}": agg(n, scs=[sc], fms=[fm]) for sc in SCRIPTS for fm in FORMATS} for n in ["S4", "S4−N′"]}
R["overall"] = {n: agg(n) for n in NAMES}

# bootstrap: S4 va eng yaxshi bazaviy usul F1 farqi (hujjat-variant boʻyicha)
def f1_of(rows):
    tp = sum(r[0] for r in rows); fp = sum(r[1] for r in rows); fn = sum(r[2] for r in rows)
    return prf(tp, fp, fn)[2]
def boot(a, b, B=1000):
    n = len(a); ds = []
    for _ in range(B):
        idx = [random.randrange(n) for _ in range(n)]
        ds.append(f1_of([a[i] for i in idx]) - f1_of([b[i] for i in idx]))
    ds.sort(); return round(ds[int(.025 * B)], 1), round(ds[int(.975 * B) - 1], 1)
R["bootstrap_F1_diff"] = {o: boot(PERDOC["S4"], PERDOC[o]) for o in ["B2 shrift", "B3 qalin+qisqa", "S4−N′"]}

# metamaʼlumot: sarlavha va yozuv
meta = collections.Counter()
for sc in SCRIPTS:
    for fm in FORMATS:
        for i in TEST:
            d = DATA[(sc, fm, i)]; F, body = FEAT[("full", sc, fm, i)]
            lv = m_model("S4")(d, F, body); md = S.metadata(d["blocks"], lv, F)
            meta["n"] += 1; meta["title"] += key(md["dc:title"]) == key(d["title"]); meta["script"] += md["script"] == sc
R["metadata"] = {"n": meta["n"], "title_acc": round(100 * meta["title"] / meta["n"], 1), "script_acc": round(100 * meta["script"] / meta["n"], 1)}
R["speed_blocks_per_s"] = int(n_ours / t_ours) if t_ours else None
json.dump(R, open("results/results3.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps({k: R[k] for k in ["corpus", "overall", "metadata", "bootstrap_F1_diff", "speed_blocks_per_s"]}, ensure_ascii=False, indent=1))
