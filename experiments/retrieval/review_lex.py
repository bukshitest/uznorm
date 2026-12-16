# -*- coding: utf-8 -*-
"""Taqrizchi talablari boʻyicha qoʻshimcha leksik tajribalar:
 A) maqola boʻyicha guruhlangan dev/test boʻlinishi (dev va test maqolalari kesishmaydi), 5 ta urugʻ;
 B) maqola darajasida klasterli bootstrap CI va klasterli permutatsiya (asosiy boʻlinish);
 C) UzMorphAnalyser va belgi n-grammlari toʻgʻridan-toʻgʻri juft taqqoslash;
 D) qatʼiy oyna (100/200 soʻz, 50% qoplanish) va BM25F (boʻlim + maqola maydonlari) bazaviy usullari;
 E) S* kechikishi: p50/p95/p99, apparat va kutubxonalar.
MRR = 1/r agar r ≤ 100, aks holda 0 (metrics funksiyasi)."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import json, time, platform, collections, numpy as np, scipy, sklearn
from ir_exp3 import *
from ir_exp3 import _cache

def grouped_split(qset, seed):
    r = np.random.RandomState(seed); a = r.permutation(len(arts)); dev_a = set(a[:len(arts) // 2])
    qa = [sec_art[list(q['rel'])[0]] for q in QS[qset]]
    dev = np.array([i for i, x in enumerate(qa) if x in dev_a]); test = np.array([i for i, x in enumerate(qa) if x not in dev_a])
    return dev, test, qa

def cl_boot(a, b, clusters, n=2000, seed=1):
    a, b, c = np.asarray(a), np.asarray(b), np.asarray(clusters); u = np.unique(c); idx = {k: np.where(c == k)[0] for k in u}
    r = np.random.RandomState(seed); out = []
    for _ in range(n):
        s = np.concatenate([idx[k] for k in r.choice(u, len(u))]); out.append((a[s] - b[s]).mean())
    return [round(100 * np.percentile(out, 2.5), 1), round(100 * np.percentile(out, 97.5), 1)]

def cl_perm(a, b, clusters, n=10000, seed=0):
    d = np.asarray(a) - np.asarray(b); c = np.asarray(clusters); u, inv = np.unique(c, return_inverse=True)
    sums = np.bincount(inv, weights=d); obs = abs(sums.sum())
    s = np.random.RandomState(seed).choice([-1, 1], size=(n, len(u)))
    return float(((np.abs(s @ sums) >= obs - 1e-9).sum() + 1) / (n + 1))

SYS = {'raw section': ('raw', 1.0), 'N′ section': ('N′', 1.0), 'N′ +hier': ('N′', 0.7), 'stem': ('N′+stem', 1.0),
       'char3-5': ('N′+char3-5', 1.0), 'S*': ('N′+char3-5', 0.7)}
R = {}
runs = {(q, m, k): evaluate(lex(q, m, tk, lam), q)['MRR'] for q in ['QT', 'QH'] for m in [False, True] for k, (tk, lam) in SYS.items()}
fileidx = {}
for q in ['QT', 'QH']:
    for m in [False, True]:
        _, ba, _ = _cache[(q, m, 'N′', 1.2, 0.75)]
        fileidx[(q, m)] = evaluate([ba.scores(TOK['N′'](x))[sec_art] for x in qtexts(q, m)], q)['MRR']

# ---------- A) guruhlangan boʻlinish
A = {}
for q in ['QT', 'QH']:
    for m in [False, True]:
        key = f"{q}|{'mixed' if m else 'L95'}"; vals = collections.defaultdict(list); pv = collections.defaultdict(list); lams = []
        for seed in range(5):
            dev, test, qa = grouped_split(q, seed)
            # λ ni guruhlangan dev da tanlash (S*)
            best = max((float(evaluate(lex(q, m, 'N′+char3-5', l), q)['MRR'][dev].mean()), l) for l in [0.5, 0.6, 0.7, 0.8, 0.9, 1.0])[1]; lams.append(best)
            sstar = evaluate(lex(q, m, 'N′+char3-5', best), q)['MRR']
            cur = {'raw section': runs[(q, m, 'raw section')], 'N′ file': fileidx[(q, m)], 'N′ section': runs[(q, m, 'N′ section')],
                   'stem': runs[(q, m, 'stem')], 'char3-5': runs[(q, m, 'char3-5')], 'S* (λ dev)': sstar}
            for k, v in cur.items(): vals[k].append(100 * v[test].mean())
            cl = np.array(qa)[test]
            pv['N′ section vs raw'].append(cl_perm(cur['N′ section'][test], cur['raw section'][test], cl))
            pv['N′ section vs N′ file'].append(cl_perm(cur['N′ section'][test], cur['N′ file'][test], cl))
            pv['S* vs N′ section'].append(cl_perm(cur['S* (λ dev)'][test], cur['N′ section'][test], cl))
            pv['char3-5 vs stem'].append(cl_perm(cur['char3-5'][test], cur['stem'][test], cl))
        A[key] = {'MRR_mean_sd': {k: [round(float(np.mean(v)), 1), round(float(np.std(v, ddof=1)), 1)] for k, v in vals.items()},
                  'cluster_perm_p_by_seed': {k: [round(x, 4) for x in v] for k, v in pv.items()}, 'lambda_by_seed': lams,
                  'n_test_by_seed': [int(len(grouped_split(q, s)[1])) for s in range(5)]}
        print(key, A[key]['MRR_mean_sd'], flush=True)
R['A_grouped_split'] = A

# ---------- B) asosiy boʻlinishda klasterli CI va p
B = {}
for q in ['QT', 'QH']:
    TEST = SPL[q][1]; cl = np.array([sec_art[list(x['rel'])[0]] for x in QS[q]])[TEST]
    for m in [False, True]:
        key = f"{q}|{'mixed' if m else 'L95'}"; g = lambda k: runs[(q, m, k)][TEST]
        comp = {'N′ section − raw section': (g('N′ section'), g('raw section')), 'N′ section − N′ file': (g('N′ section'), fileidx[(q, m)][TEST]),
                'N′+hier − N′ section': (g('N′ +hier'), g('N′ section')), 'S* − N′ section': (g('S*'), g('N′ section')), 'char3-5 − stem': (g('char3-5'), g('stem'))}
        B[key] = {k: {'delta': round(100 * float((a - b).mean()), 1), 'cluster_CI': cl_boot(a, b, cl), 'query_perm_p': round(perm(a, b), 4),
                      'cluster_perm_p': round(cl_perm(a, b, cl), 4), 'n_queries': int(len(a)), 'n_articles': int(len(np.unique(cl)))} for k, (a, b) in comp.items()}
        print(key, {k: (v['delta'], v['cluster_CI'], v['cluster_perm_p']) for k, v in B[key].items()}, flush=True)
R['B_cluster_stats_main_split'] = B

# ---------- D) qatʼiy oyna va BM25F
def windows(qset, mixed, size, tk):
    texts = section_texts(qset, mixed); toks = [TOK[tk](t) for t in texts]; wtoks, wsecs = [], []
    for a in range(len(arts)):
        ids = [i for i in range(N) if sec_art[i] == a]; seq = [(w, i) for i in ids for w in toks[i]]
        step = size // 2
        for st in range(0, max(1, len(seq) - step), step):
            ch = seq[st:st + size]
            if not ch: break
            wtoks.append([w for w, _ in ch]); wsecs.append(sorted({i for _, i in ch}))
    return BM25(wtoks), wsecs

def run_windows(qset, mixed, size, tk):
    bm, ws = windows(qset, mixed, size, tk); out = []
    for x in qtexts(qset, mixed):
        s = bm.scores(TOK[tk](x)); sec = np.full(N, -1.0)
        for j in np.argsort(-s)[:2000]:
            for i in ws[j]:
                if s[j] > sec[i]: sec[i] = s[j]
        out.append(sec)
    return evaluate(out, qset)['MRR']

def bm25f(qset, mixed, tk, wa, k1=1.2, b=0.75):
    st = [TOK[tk](t) for t in section_texts(qset, mixed)]; at = [[] for _ in arts]
    for i, t in enumerate(st): at[sec_art[i]] += t
    vocab = {}; 
    def tfm(docs, rows_map):
        rows, cols, vals = [], [], []
        for i, d in enumerate(docs):
            for w, c in collections.Counter(d).items(): rows.append(i); cols.append(vocab.setdefault(w, len(vocab))); vals.append(c)
        return rows, cols, vals
    rs, cs, vs = tfm(st, None); ra, ca, va = tfm(at, None); V = len(vocab)
    from scipy import sparse
    Ts = sparse.csr_matrix((vs, (rs, cs)), shape=(N, V), dtype=np.float32); Ta = sparse.csr_matrix((va, (ra, ca)), shape=(len(arts), V), dtype=np.float32)
    ls = np.asarray(Ts.sum(1)).ravel(); la = np.asarray(Ta.sum(1)).ravel()
    ns = sparse.diags(1 / (1 - b + b * ls / ls.mean())) @ Ts; na = sparse.diags(1 / (1 - b + b * la / la.mean())) @ Ta
    tf = (ns + wa * na[sec_art]).tocsr()                               # maydonlar boʻyicha vaznli normallashtirilgan tf
    df = np.bincount(Ts.indices, minlength=V); idf = np.log(1 + (N - df + 0.5) / (df + 0.5))
    tf = tf.tocoo(); W = sparse.csc_matrix((tf.data * (k1 + 1) / (tf.data + k1) * idf[tf.col], (tf.row, tf.col)), shape=(N, V))
    out = []
    for x in qtexts(qset, mixed):
        idx = [vocab[w] for w in TOK[tk](x) if w in vocab]
        out.append(np.asarray(W @ np.bincount(idx, minlength=V).astype(np.float32)).ravel() if idx else np.zeros(N))
    return evaluate(out, qset)['MRR']

D = {}
for q in ['QT', 'QH']:
    DEV, TEST = SPL[q]
    for m in [False, True]:
        key = f"{q}|{'mixed' if m else 'L95'}"; row = {}
        for size in [100, 200]:
            for tk in ['N′', 'N′+char3-5']:
                v = run_windows(q, m, size, tk); row[f'window {size} ({tk})'] = {'MRR': round(100 * float(v[TEST].mean()), 1), 'p_vs_S*': round(perm(v[TEST], runs[(q, m, 'S*')][TEST]), 4)}
        for tk in ['N′', 'N′+char3-5']:
            bestw = max((float(bm25f(q, m, tk, w)[DEV].mean()), w) for w in [0.05, 0.1, 0.2, 0.3, 0.5])[1]
            v = bm25f(q, m, tk, bestw); row[f'BM25F ({tk}), w_file={bestw}'] = {'MRR': round(100 * float(v[TEST].mean()), 1), 'p_vs_S*': round(perm(v[TEST], runs[(q, m, 'S*')][TEST]), 4),
                                                                              'p_vs_hier_same_tok': round(perm(v[TEST], evaluate(lex(q, m, tk, 0.7), q)['MRR'][TEST]), 4)}
        row['S* (reference)'] = {'MRR': round(100 * float(runs[(q, m, 'S*')][TEST].mean()), 1)}
        D[key] = row; print(key, {k: v['MRR'] for k, v in row.items()}, flush=True)
R['D_window_bm25f'] = D

# ---------- E) kechikish
q = 'QH'; m = True; tk = 'N′+char3-5'; lex(q, m, tk, 0.7)
bs, ba, _ = _cache[(q, m, tk, 1.2, 0.75)]; qs = qtexts(q, m)
for x in qs[:50]: bs.scores(TOK[tk](x))
times = []
for rep in range(5):
    for x in qs:
        t0 = time.perf_counter(); qt = TOK[tk](x); s = 0.7 * minmax(bs.scores(qt)) + 0.3 * minmax(ba.scores(qt))[sec_art]; np.argsort(-s, kind='stable')[:10]; times.append(time.perf_counter() - t0)
t = 1000 * np.array(times)
R['E_latency_S*_QH_mixed'] = {'queries': len(qs), 'repetitions': 5, 'ms_mean': round(float(t.mean()), 2), 'ms_sd': round(float(t.std()), 2),
    'ms_p50': round(float(np.percentile(t, 50)), 2), 'ms_p95': round(float(np.percentile(t, 95)), 2), 'ms_p99': round(float(np.percentile(t, 99)), 2),
    'index_nnz_section': int(bs.W.nnz), 'index_nnz_file': int(ba.W.nnz), 'index_MB_float32_csc': round((bs.W.data.nbytes + bs.W.indices.nbytes + bs.W.indptr.nbytes + ba.W.data.nbytes + ba.W.indices.nbytes + ba.W.indptr.nbytes) / 2**20, 1),
    'hardware': 'Intel Xeon @ 2.10GHz, 2 vCPU, 1 thread per core, 7 GB RAM (cloud VM)', 'software': f'Python {platform.python_version()}, NumPy {np.__version__}, SciPy {scipy.__version__}, scikit-learn {sklearn.__version__}',
    'note': 'single process, warm-up 50 queries, includes tokenization, both BM25 indexes, min–max fusion and full sort of 1208 sections'}
print(R['E_latency_S*_QH_mixed'])
json.dump(R, open('results_review.json', 'w'), indent=1, ensure_ascii=False)
