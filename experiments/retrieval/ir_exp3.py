# -*- coding: utf-8 -*-
"""Kengaytirilgan leksik tajribalar (embedding modellarisiz):
 QT — mashq soʻrovlari (relevant: ota maqolaning barcha boʻlimlari), QH — sarlavha soʻrovlari (relevant: aynan oʻsha boʻlim, indeksdan sarlavhalar olib tashlanadi).
 Tokenlash: raw, N′, N′+prefiks-k, N′+belgi n-grammlari, N′+UzMorphAnalyser; RM3; LSA; LSA bilan gibrid; shovqin; bootstrap CI."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import json, random, collections, re, time, numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from uzir import *
S = json.load(open('sections_v.json')); QJ = json.load(open('queries_v.json'))
arts = sorted({s['article'] for s in S}); aidx = {a: i for i, a in enumerate(arts)}
sec_art = np.array([aidx[s['article']] for s in S]); N = len(S)
rng = random.Random(2026); SCR = ['L95', 'Kir', 'L26']
art_script = {a: rng.choice(SCR) for a in arts}; qt_script = [rng.choice(SCR) for _ in QJ]
split = lambda v: v.split(' \n ', 1)
# --- soʻrov toʻplamlari
QT = [{'text': {sc: q['v'][sc] for sc in SCR}, 'rel': set(np.where(sec_art == aidx[q['article']])[0]), 'script': qt_script[i]} for i, q in enumerate(QJ)]
H = [split(s['v']['L95'])[0] for s in S]; cnt = collections.Counter(h.lower() for h in H)
hid = [i for i, h in enumerate(H) if cnt[h.lower()] == 1 and len(h.split()) >= 2]
rng2 = random.Random(11); QH = [{'text': {sc: split(S[i]['v'][sc])[0] for sc in SCR}, 'rel': {i}, 'script': rng2.choice(SCR)} for i in hid]
def dev_test(n, seed):
    p = np.random.RandomState(seed).permutation(n); return np.sort(p[:n // 2]), np.sort(p[n // 2:])
SPL = {'QT': dev_test(len(QT), 7), 'QH': dev_test(len(QH), 8)}
# Maqola boʻyicha guruhlangan boʻlinish (neyron tajribalar uchun, urugʻ 0): test maqolalari 50%, tekshiruv (val) maqolalari 10%, oʻqitish maqolalari 40%.
# SPLG[q] = (val maqolalari soʻrovlari, test maqolalari soʻrovlari); oʻqitish maqolalari soʻrovlari baholashda ishlatilmaydi.
_pa = np.random.RandomState(0).permutation(len(arts)); _nt = len(arts) // 2; _nv = len(arts) // 10
ART_TEST, ART_VAL, ART_TRAIN = set(_pa[:_nt]), set(_pa[_nt:_nt + _nv]), set(_pa[_nt + _nv:])
def _gsplit(qs):
    qa = [sec_art[min(q['rel'])] for q in qs]
    return np.array([i for i, a in enumerate(qa) if a in ART_VAL]), np.array([i for i, a in enumerate(qa) if a in ART_TEST])
SPLG = {'QT': _gsplit(QT), 'QH': _gsplit(QH)}
QS = {'QT': QT, 'QH': QH}

# --- tokenlashlar
def ngr(tok, lo=3, hi=5):
    def f(t):
        out = []
        for w in tok(t):
            w2 = f'#{w}#'
            out += [w2[i:i + n] for n in range(lo, hi + 1) for i in range(max(1, len(w2) - n + 1))]
        return out
    return f
def prefix(k): return lambda t: [w[:k] for w in tok_norm(t)]
TOK = {'raw': tok_raw, 'N′': tok_norm, 'N′+stem': make_tok_stem(), 'N′+prefix5': prefix(5), 'N′+prefix4': prefix(4),
       'N′+prefix6': prefix(6), 'N′+char3-5': ngr(tok_norm)}

def section_texts(qset, mixed):
    out = []
    for s in S:
        h, b = split(s['v'][art_script[s['article']] if mixed else 'L95'])
        out.append(b if qset == 'QH' else h + ' ' + b)
    return out
def qtexts(qset, mixed): return [q['text'][q['script'] if mixed else 'L95'] for q in QS[qset]]

def metrics(order, rel):
    r = np.isin(order[:100], list(rel)).astype(float); first = np.argmax(r) if r.any() else None
    nrel = len(rel); g = (r[:10] / np.log2(np.arange(2, 12))).sum(); ideal = (1 / np.log2(np.arange(2, 2 + min(10, nrel)))).sum()
    return {'MRR': 1 / (first + 1) if first is not None else 0., 'S@1': r[:1].max(), 'S@10': r[:10].max(), 'nDCG@10': g / ideal,
            'R@100': r.sum() / nrel}
def evaluate(scores_list, qset):
    out = collections.defaultdict(list)
    for sc, q in zip(scores_list, QS[qset]):
        for k, v in metrics(np.argsort(-sc, kind='stable'), q['rel']).items(): out[k].append(v)
    return {k: np.array(v) for k, v in out.items()}
def mean(res, idx): return {k: round(100 * float(v[idx].mean()), 1) for k, v in res.items()}
def perm(a, b, n=10000):
    d = a - b; s = np.random.RandomState(0).choice([-1, 1], size=(n, len(d)))
    return float(((np.abs((s * d).mean(1)) >= abs(d.mean()) - 1e-12).sum() + 1) / (n + 1))
def boot(a, n=2000):
    r = np.random.RandomState(1); m = [a[r.randint(0, len(a), len(a))].mean() for _ in range(n)]
    return [round(100 * np.percentile(m, 2.5), 1), round(100 * np.percentile(m, 97.5), 1)]

_cache = {}
def lex(qset, mixed, tk, lam=1.0, k1=1.2, b=0.75, rm3=None):
    key = (qset, mixed, tk, k1, b)
    if key not in _cache:
        st = [TOK[tk](t) for t in section_texts(qset, mixed)]; at = [[] for _ in arts]
        for i, t in enumerate(st): at[sec_art[i]] += t
        _cache[key] = (BM25(st, k1, b), BM25(at, k1, b), st)
    bs, ba, st = _cache[key]; out = []
    for q in qtexts(qset, mixed):
        qt = TOK[tk](q)
        if rm3:
            fb, nt, w0 = rm3; s0 = bs.scores(qt); top = np.argsort(-s0)[:fb]
            c = collections.Counter()
            for d in top:
                L = len(st[d]) or 1
                for w, f in collections.Counter(st[d]).items(): c[w] += f / L
            exp = [w for w, _ in c.most_common(nt)]
            qv = collections.Counter({w: w0 / len(qt) for w in qt}) if qt else collections.Counter()
            tot = sum(c[w] for w in exp) or 1
            for w in exp: qv[w] += (1 - w0) * c[w] / tot
            idx = [(bs.vocab[w], v) for w, v in qv.items() if w in bs.vocab]
            vec = np.zeros(len(bs.vocab), np.float32)
            for j, v in idx: vec[j] += v
            s = np.asarray(bs.W @ vec).ravel()
        else:
            s = bs.scores(qt)
        if lam < 1: s = lam * minmax(s) + (1 - lam) * minmax(ba.scores(qt))[sec_art]
        out.append(s)
    return out

def lsa(qset, mixed, dim=300):
    docs = [' '.join(tok_norm(t)) for t in section_texts(qset, mixed)]
    vec = TfidfVectorizer(token_pattern=r'\S+', sublinear_tf=True, min_df=2); X = vec.fit_transform(docs)
    svd = TruncatedSVD(dim, random_state=0); D = svd.fit_transform(X); D /= np.linalg.norm(D, axis=1, keepdims=True) + 1e-9
    Qm = svd.transform(vec.transform([' '.join(tok_norm(q)) for q in qtexts(qset, mixed)])); Qm /= np.linalg.norm(Qm, axis=1, keepdims=True) + 1e-9
    return [D @ q for q in Qm]

APOS = ["'", "`", "‘", "’", "ʼ", "ʻ", ""]
def noisy(t, p, seed):
    r = random.Random(int(seed))
    return re.sub(r"[ʻʼ'‘’`]", lambda m: r.choice(APOS) if r.random() < p else m.group(0), t)

if __name__ == '__main__':
    R = {'info': {'QT': len(QT), 'QH': len(QH), 'sections': N}}
    for qset in ['QT', 'QH']:
        DEV, TEST = SPL[qset]; R[qset] = {}
        for mixed in [False, True]:
            sc = 'mixed' if mixed else 'L95'; base = None
            res = {}
            for tk in TOK:
                for lam in [1.0, 0.7]:
                    r_ = evaluate(lex(qset, mixed, tk, lam), qset); res[f'{tk}|λ={lam}'] = r_
            # RM3 (N′, λ=1) parametrlari dev da
            best = max(((mean(evaluate(lex(qset, mixed, 'N′', 1.0, rm3=(fb, nt, w0)), qset), DEV)['MRR'], (fb, nt, w0))
                        for fb in [5, 10] for nt in [10, 20] for w0 in [0.5, 0.7]))
            res[f'N′+RM3{best[1]}|λ=1.0'] = evaluate(lex(qset, mixed, 'N′', 1.0, rm3=best[1]), qset)
            L = lsa(qset, mixed); res['LSA-300 (N′)'] = evaluate(L, qset)
            lexs = lex(qset, mixed, 'N′', 0.7 if qset == 'QT' else 1.0)
            res['S + LSA (RRF)'] = evaluate([rrf(a, b) for a, b in zip(lexs, L)], qset)
            al = max(((mean(evaluate([a_ * minmax(b) + (1 - a_) * minmax(a) for a, b in zip(lexs, L)], qset), DEV)['MRR'], a_) for a_ in [.1, .2, .3, .4, .5]))[1]
            res[f'S + LSA (CC, α={al})'] = evaluate([al * minmax(b) + (1 - al) * minmax(a) for a, b in zip(lexs, L)], qset)
            R[qset][sc] = {k: {**mean(v, TEST), 'CI_MRR': boot(v['MRR'][TEST])} for k, v in res.items()}
            ref = res['N′|λ=1.0']['MRR'][TEST]
            R[qset][sc]['p_vs_N′(MRR)'] = {k: round(perm(v['MRR'][TEST], ref), 4) for k, v in res.items() if k != 'N′|λ=1.0'}
            R[qset][sc]['p_raw_vs_N′(MRR)'] = round(perm(res['raw|λ=1.0']['MRR'][TEST], ref), 4)
            print(qset, sc, flush=True)
            for k, v in R[qset][sc].items():
                if isinstance(v, dict) and 'MRR' in v: print(f'  {k:32s} MRR {v["MRR"]:5.1f} {v["CI_MRR"]}  S@1 {v["S@1"]:5.1f} S@10 {v["S@10"]:5.1f} nDCG {v["nDCG@10"]:5.1f}')
            print('  p vs N′:', R[qset][sc]['p_vs_N′(MRR)'])
    # BM25 parametr sezgirligi (QH, aralash, dev)
    R['k1b_grid_QH_mixed_dev'] = {f'k1={k1},b={b}': mean(evaluate(lex('QH', True, 'N′', 1.0, k1, b), 'QH'), SPL['QH'][0])['MRR']
                                  for k1 in [0.9, 1.2, 1.5, 2.0] for b in [0.4, 0.6, 0.75, 0.9]}
    print('k1/b grid', R['k1b_grid_QH_mixed_dev'])
    # apostrof shovqini (QH, bitta yozuv, test): soʻrovlardagi apostroflar p ehtimol bilan tasodifiy variantga almashtiriladi
    R['noise_QH_L95_test'] = {}
    TEST = SPL['QH'][1]
    st_raw = [tok_raw(t) for t in section_texts('QH', False)]; st_n = [tok_norm(t) for t in section_texts('QH', False)]
    braw, bn = BM25(st_raw), BM25(st_n)
    hasap = [i for i in TEST if re.search(r"[ʻʼ'‘’`]", QH[i]['text']['L95'])]
    for p in [0.0, 0.5, 1.0]:
        qs = [noisy(QH[i]['text']['L95'], p, i) for i in hasap]
        a = [metrics(np.argsort(-braw.scores(tok_raw(q)), kind='stable'), QH[i]['rel'])['MRR'] for q, i in zip(qs, hasap)]
        b = [metrics(np.argsort(-bn.scores(tok_norm(q)), kind='stable'), QH[i]['rel'])['MRR'] for q, i in zip(qs, hasap)]
        R['noise_QH_L95_test'][f'p={p}'] = {'n': len(hasap), 'raw': round(100 * np.mean(a), 1), 'N′': round(100 * np.mean(b), 1)}
    print('noise', R['noise_QH_L95_test'])
    json.dump(R, open('results_lex3.json', 'w'), indent=1, ensure_ascii=False)
