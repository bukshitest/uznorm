# -*- coding: utf-8 -*-
"""Tajribalar: ochiq maʼlumotlarda (UDHR uzn_cyrl/uzn_latn, lotin-kirill istisnolari,
UzTransliterator istisnolari) normallashtirish usullarini solishtirish.
Barcha raqamlar shu skript chiqishidan olinadi. Tasodifiy jarayonlar uchun seed = 2026."""
import os, sys, re, json, random, time, unicodedata, subprocess, csv, collections
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import uznorm as Z
from UzTransliterator import UzTransliterator as UT

random.seed(2026)
OK, TT = Z.OKINA, Z.TUTUQ
APOS = "'`‘’ʻʼ"
ut = UT()

# ---------------------------------------------------------------- maʼlumotlar
def read(p): return open(p, encoding="utf-8").read().splitlines()
cyr_lines = read("data/udhr2/uzn_cyrl.txt"); lat_lines = read("data/udhr2/uzn_latn.txt")
assert len(cyr_lines) == len(lat_lines)
TOK = Z.TOKEN
def toks(s): return TOK.findall(unicodedata.normalize("NFC", s))

def l95_to_l26(w):
    """Qonundagi almashtirishlar: oʻ→ö, gʻ→ğ, sh→ş, ch→ç; tutuqli sʼh→sh (lotin-kirill kabi)."""
    w = w.replace("s" + TT + "h", "\x00").replace("S" + TT + "h", "\x01")
    for a, b in [("o" + OK, "ö"), ("O" + OK, "Ö"), ("g" + OK, "ğ"), ("G" + OK, "Ğ"),
                 ("sh", "ş"), ("Sh", "Ş"), ("SH", "Ş"), ("ch", "ç"), ("Ch", "Ç"), ("CH", "Ç")]:
        w = w.replace(a, b)
    return w.replace("\x00", "sh").replace("\x01", "Sh")

aligned_lines = []          # (cyr_tokens, l95_tokens, l26_tokens)
n_lines = 0
for c, l in zip(cyr_lines, lat_lines):
    tc, tl = toks(c), toks(l)
    if not tc and not tl: continue
    n_lines += 1
    if len(tc) == len(tl) and tc:
        aligned_lines.append((tc, tl, [l95_to_l26(x) for x in tl]))
pairs = [(a, b, d) for tc, tl, t26 in aligned_lines for a, b, d in zip(tc, tl, t26)]

# Gold sifatini tekshirish: kirill va lotin tokenlari bosh harfi mosmi (notoʻgʻri hizalanishni aniqlash)
def first_ok(c, l):
    m = {"а":"a","б":"b","в":"v","г":"g","д":"d","е":"ey","ё":"y","ж":"j","з":"z","и":"i","й":"y","к":"k","л":"l","м":"m","н":"n","о":"o",
         "п":"p","р":"r","с":"s","т":"t","у":"u","ф":"f","х":"x","ц":"st","ч":"c","ш":"s","э":"e","ю":"y","я":"y","ў":"o","қ":"q","ғ":"g","ҳ":"h"}
    return l[:1].lower() in m.get(c[:1].lower(), c[:1].lower())
bad = [(a, b) for a, b, _ in pairs if not first_ok(a, b)]

# ---------------------------------------------------------------- usullar
def nfc_low(w): return unicodedata.normalize("NFC", w).lower()

NAIVE_C2L = dict(Z.C2L); NAIVE_C2L.update({"е": "e", "ц": "ts"})
NAIVE_L26 = {"ö": "o" + OK, "ğ": "g" + OK, "ş": "sh", "ç": "ch"}

def S0(line): return list(line)
def S1(line): return [nfc_low(w) for w in line]
def S1p(line): return [re.sub("[" + APOS + "]", "", nfc_low(w)) for w in line]
def S2(line):
    out = []
    for w in line:
        w = nfc_low(w)
        w = "".join(NAIVE_C2L.get(ch, NAIVE_L26.get(ch, ch)) for ch in w)
        out.append(w)
    return out
HAS_CYR = re.compile("[Ѐ-ӿ]")
def S3(line):
    out = []
    for w in line:
        w0 = unicodedata.normalize("NFC", w)
        if HAS_CYR.search(w0): r = ut.transliterate(w0, from_="cyr", to="nlt")
        elif re.search("[öğşçÖĞŞÇ]", w0): r = w0
        else: r = ut.transliterate(w0, from_="lat", to="nlt")
        out.append(r.lower())
    return out

# lotin-kirill: Node orqali bir martada
LK_CACHE = {}
def lk_batch(words, frm, to):
    todo = [w for w in set(words) if (w, frm, to) not in LK_CACHE]
    if todo:
        js = ("import {createTransliterator} from 'lotin-kirill';const t=createTransliterator();"
              "const fs=await import('fs');const a=JSON.parse(fs.readFileSync(0,'utf8'));"
              f"process.stdout.write(JSON.stringify(a.map(w=>t.transliterate(w,{{from:'{frm}',to:'{to}'}}))));")
        r = subprocess.run(["node", "--input-type=module", "-e", js], input=json.dumps(todo), capture_output=True,
                           text=True, cwd="data/lk")
        for w, o in zip(todo, json.loads(r.stdout)): LK_CACHE[(w, frm, to)] = o
    return [LK_CACHE[(w, frm, to)] for w in words]
def S3b(line): return [x.lower() for x in lk_batch([unicodedata.normalize("NFC", w) for w in line], "auto", "latin2026")]

def S4(line): return Z.normalize(" ".join(line))
def make_ablation(skipH=False, skipA=False):
    def f(line):
        toks_ = Z.TOKEN.findall(Z.U(" ".join(line)))
        if not skipA:
            toks_ = Z.Q(toks_)
        if skipH:
            hs = [(t, Z.script(t) if Z.script(t) not in (None, "L95?") else "L95") for t in toks_]
        else:
            hs = Z.H(toks_)
        out = []
        for t, s in hs:
            a = re.sub("[" + APOS + "]", OK, t) if skipA else Z.A(t)
            out.append(Z.PHI(Z.T(a, s)))
        return out
    return f
S4H = make_ablation(skipH=True); S4A = make_ablation(skipA=True)
METHODS = [("S0", S0), ("S1", S1), ("S1′", S1p), ("S2", S2), ("S3", S3), ("S3b", S3b), ("S4", S4), ("S4−H", S4H), ("S4−A", S4A)]

# UzTransliterator istisnolarini bizning lugʻatga yuklash (ochiq, MIT)
P = "/usr/local/lib/python3.13/site-packages/UzTransliterator/"
exc = {}
for row in csv.reader(open(P + "cyr_exwords.csv", encoding="utf-8")):
    if len(row) == 2: exc[row[1].lower()] = row[0].lower()
for row in csv.reader(open(P + "lat_exwords.csv", encoding="utf-8")):
    if len(row) == 2: exc[row[0].lower()] = row[1].lower()
def fixap(w): return Z.A(w)
Z.EXC_CYR.update({k: fixap(v) for k, v in exc.items()})

# ---------------------------------------------------------------- 1) transliteratsiya aniqligi (kirill → lotin)
def lev(a, b):
    d = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, cb in enumerate(b, 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (ca != cb))
    return d[-1]
def canon_ap(w): return re.sub("[" + APOS + "]", lambda m: m.group(0), w)

def translit_eval(cyr, gold95, gold26):
    res = {}
    n = len(cyr)
    # S2
    s2_95 = ["".join(NAIVE_C2L.get(ch, ch) for ch in w.lower()) for w in cyr]
    s3_95 = [ut.transliterate(w, from_="cyr", to="lat").lower() for w in cyr]
    s3_26 = [ut.transliterate(w, from_="cyr", to="nlt").lower() for w in cyr]
    lk95 = [x.lower() for x in lk_batch(cyr, "cyrillic", "latin1995")]
    lk26 = [x.lower() for x in lk_batch(cyr, "cyrillic", "latin2026")]
    s4_95 = [Z.T(Z.A(w.lower()), "Kir") for w in cyr]
    s4_26 = [l95_to_l26(x) for x in s4_95]
    s2_26 = [l95_to_l26(x) for x in s2_95]
    g95 = [w.lower() for w in gold95]; g26 = [w.lower() for w in gold26]
    def score(pred, gold):
        acc = sum(p == g for p, g in zip(pred, gold)) / len(gold)
        cer = sum(lev(p, g) for p, g in zip(pred, gold)) / sum(len(g) for g in gold)
        return round(100 * acc, 2), round(100 * cer, 2)
    # imlo belgisini hisobga olmasdan ham (apostrof kodi farqi)
    def unify(ws): return [re.sub("[" + APOS + "]", "'", w) for w in ws]
    for name, p95, p26 in [("S2", s2_95, s2_26), ("S3", s3_95, s3_26), ("S3b", lk95, lk26), ("S4", s4_95, s4_26)]:
        res[name] = {"K→L95": score(p95, g95), "K→L26": score(p26, g26),
                     "K→L95 (apostrof kodisiz)": score(unify(p95), unify(g95))}
    return res, n

types = {}
for a, b, d in pairs:
    types.setdefault((a.lower(), b.lower()), d.lower())
ty_c = [k[0] for k in types]; ty_95 = [k[1] for k in types]; ty_26 = list(types.values())
R = {"udhr": {"lines": n_lines, "aligned_lines": len(aligned_lines), "tokens": len(pairs), "types": len(types),
              "suspect_alignment": len(bad), "suspect_examples": bad[:15]}}
R["translit_udhr"], _ = translit_eval(ty_c, ty_95, ty_26)

# lotin-kirill istisnolari (oʻzlashgan soʻzlar) — UzTransliterator roʻyxatida yoʻqlari
lkex = json.loads(subprocess.run(["node", "--input-type=module", "-e",
       "import {exceptions} from 'lotin-kirill/exceptions';process.stdout.write(JSON.stringify(exceptions))"],
       capture_output=True, text=True, cwd="data/lk").stdout)
lk_pairs = [(e["cyrillic"].lower(), e["latin1995"].lower()) for e in lkex if "cyrillic" in e and "latin1995" in e]
lk_test = [(c, l) for c, l in lk_pairs if c not in exc]
R["loan"] = {"lotin_kirill_exceptions": len(lk_pairs), "test_not_in_UzT_list": len(lk_test)}
R["translit_loan"], _ = translit_eval([c for c, _ in lk_test], [Z.A(l) for _, l in lk_test], [l95_to_l26(Z.A(l)) for _, l in lk_test])

# ---------------------------------------------------------------- 2) invariantlik IR (gap kontekstida, tokenlar boʻyicha)
def ir_eval(fn):
    ok = tot = 0
    for tc, tl, t26 in aligned_lines:
        a, b, c = fn(tc), fn(tl), fn(t26)
        if not (len(a) == len(b) == len(c) == len(tc)):
            tot += len(tc); continue
        for x, y, z in zip(a, b, c):
            tot += 1; ok += (x == y == z)
    return ok, tot
def boot_ci(flags, B=1000):
    n = len(flags); rs = []
    for _ in range(B):
        s = sum(flags[random.randrange(n)] for _ in range(n)); rs.append(s / n)
    rs.sort(); return round(100 * rs[int(.025 * B)], 1), round(100 * rs[int(.975 * B) - 1], 1)
def ir_flags(fn):
    fl = []
    for tc, tl, t26 in aligned_lines:
        a, b, c = fn(tc), fn(tl), fn(t26)
        if not (len(a) == len(b) == len(c) == len(tc)): fl += [0] * len(tc); continue
        fl += [int(x == y == z) for x, y, z in zip(a, b, c)]
    return fl
R["IR"] = {}
FLAGS = {}
for name, fn in METHODS:
    fl = ir_flags(fn); FLAGS[name] = fl
    R["IR"][name] = {"IR": round(100 * sum(fl) / len(fl), 2), "CI95": boot_ci(fl)}

# McNemar S4 vs S3, S4 vs S3b, S4 vs S2
from math import comb
def mcnemar(f1, f2):
    b = sum(1 for x, y in zip(f1, f2) if x and not y); c = sum(1 for x, y in zip(f1, f2) if y and not x)
    n = b + c; k = min(b, c)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return b, c, p
R["mcnemar"] = {f"S4 vs {o}": mcnemar(FLAGS["S4"], FLAGS[o]) for o in ["S3", "S3b", "S2", "S1"]}

# ---------------------------------------------------------------- 3) lugʻatlar kesishmasi J (butun hujjat)
def J(fn):
    vc = set(x for line in cyr_lines for x in fn(toks(line)))
    vl = set(x for line in lat_lines for x in fn(toks(line)))
    return round(len(vc & vl) / len(vc | vl), 3)
R["J"] = {name: J(fn) for name, fn in METHODS}

# ---------------------------------------------------------------- 4) shovqin testi (lotin 1995 tokenlari, gap kontekstida)
HOMO_L = {v: k for k, v in Z.CYR2LAT_HOMO.items()}
def p1(w):
    idx = [i for i, ch in enumerate(w) if ch in APOS]
    if not idx: return None
    w = list(w)
    for i in idx: w[i] = random.choice([x for x in APOS if x != w[i]])
    return "".join(w)
def p2(w):
    idx = [i for i, ch in enumerate(w) if ch.lower() in HOMO_L]
    if not idx: return None
    i = random.choice(idx); w = list(w); w[i] = HOMO_L[w[i].lower()]; return "".join(w)
def p3(w): return random.choice([w.upper(), w.capitalize(), w.swapcase()])
def p4(w): q = random.choice([("‘", "’"), ("'", "'"), ("`", "'"), ("’", "’")]); return q[0] + w + q[1]
def p5(w):
    i = random.randrange(1, max(2, len(w))); return w[:i] + random.choice(["­", "​", "‌"]) + w[i:]
PERT = [("π1", p1), ("π2", p2), ("π3", p3), ("π4", p4), ("π5", p5)]
APLEX = open("data/apertium_lex.txt", encoding="utf-8").read().split()
def noise_eval(fn, pert):
    items = [(w, pert(w)) for w in APLEX]
    items = [(w, v) for w, v in items if v is not None]
    if fn is S3b:
        A_ = lk_batch([w for w, _ in items], "auto", "latin2026"); B_ = lk_batch([v for _, v in items], "auto", "latin2026")
        ok = sum(a.lower() == b.lower() for a, b in zip(A_, B_))
    else:
        ok = sum(fn([v]) == fn([w]) for w, v in items)
    return round(100 * ok / len(items), 2), len(items)
R["noise"] = {}
for name, fn in METHODS:
    if name in ("S0",): continue
    random.seed(2026)
    R["noise"][name] = {pn: noise_eval(fn, pf) for pn, pf in PERT}
    print("noise", name, R["noise"][name], flush=True)

# ---------------------------------------------------------------- 5) minimal juftlar MR
lex = set(w.lower() for w in ty_95) | set(Z.A(l) for _, l in lk_pairs) | set(APLEX)
for row in csv.reader(open(P + "cyr_exwords.csv", encoding="utf-8")):
    if row: lex.add(Z.A(row[0].lower()))
UMA = "/usr/local/lib/python3.13/site-packages/UzMorphAnalyser/"
for fn_ in ["non_affixed_stems.csv", "exception_stems.csv", "small_stems.csv", "number_stems.csv"]:
    for row in csv.reader(open(UMA + fn_, encoding="utf-8")):
        if row and row[0]: lex.add(Z.A(row[0].strip().lower()))
lex = {w for w in lex if re.fullmatch("[a-zʻʼ]+", w)}
by_strip = collections.defaultdict(set)
for w in lex: by_strip[re.sub("[ʻʼ]", "", w)].add(w)
mpairs = [(u, v) for s, g in by_strip.items() if len(g) > 1 for u in g for v in g if u < v]
random.seed(5); R["minimal_pairs"] = {"lexicon": len(lex), "pairs": len(mpairs), "examples": random.sample(mpairs, min(25, len(mpairs)))}
def mr_eval(fn, noisy=False):
    m = 0
    if fn is S3b:
        U_ = [u.replace(OK, "'").replace(TT, "'") if noisy else u for u, v in mpairs]
        V_ = [v.replace(OK, "'").replace(TT, "'") if noisy else v for u, v in mpairs]
        a_ = lk_batch(U_, "auto", "latin2026"); b_ = lk_batch(V_, "auto", "latin2026")
        return round(100 * sum(x.lower() == y.lower() for x, y in zip(a_, b_)) / len(mpairs), 1)
    for u, v in mpairs:
        uu = u.replace(OK, "'").replace(TT, "'") if noisy else u
        vv = v.replace(OK, "'").replace(TT, "'") if noisy else v
        m += (fn([uu]) == fn([vv]))
    return round(100 * m / len(mpairs), 1) if mpairs else None
R["MR"] = {name: {"standart": mr_eval(fn), "ASCII apostrof": mr_eval(fn, True)} for name, fn in METHODS}

# ---------------------------------------------------------------- 6) tezlik
text = " ".join(lat_lines + cyr_lines) * 20
t0 = time.perf_counter(); out = Z.normalize(text); dt = time.perf_counter() - t0
R["speed"] = {"tokens": len(out), "sec": round(dt, 3), "tok_per_sec": int(len(out) / dt)}

json.dump(R, open("results/results.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(R, ensure_ascii=False, indent=1)[:6000])
