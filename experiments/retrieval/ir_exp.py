# -*- coding: utf-8 -*-
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import json, random, sys, time, numpy as np
from uzir import *
S = json.load(open('sections_v.json')); Q = json.load(open('queries_v.json'))
arts = sorted({s['article'] for s in S}); aidx = {a: i for i, a in enumerate(arts)}
sec_art = np.array([aidx[s['article']] for s in S])
rng = random.Random(2026); SCR = ['L95', 'Kir', 'L26']
art_script = {a: rng.choice(SCR) for a in arts}
q_script = [rng.choice(SCR) for _ in Q]

def collection(mixed):
    secs = [s['v'][art_script[s['article']] if mixed else 'L95'] for s in S]
    qs = [q['v'][q_script[i] if mixed else 'L95'] for i, q in enumerate(Q)]
    return secs, qs

def evaluate(rank_lists):
    """rank_lists: har bir so'rov uchun bo'limlar indekslari tartibi. Relevant = ota maqola bo'limlari."""
    m = {'S@1': [], 'S@5': [], 'S@10': [], 'MRR': [], 'nDCG@10': [], 'R@20': []}
    for qi, r in enumerate(rank_lists):
        rel = (sec_art[r] == aidx[Q[qi]['article']]).astype(float)
        nrel = int((sec_art == aidx[Q[qi]['article']]).sum())
        first = np.argmax(rel) if rel.any() else None
        m['S@1'].append(rel[:1].max()); m['S@5'].append(rel[:5].max()); m['S@10'].append(rel[:10].max())
        m['MRR'].append(1 / (first + 1) if first is not None else 0)
        g = (rel[:10] / np.log2(np.arange(2, 12))).sum(); ideal = (1 / np.log2(np.arange(2, 2 + min(10, nrel)))).sum()
        m['nDCG@10'].append(g / ideal); m['R@20'].append(rel[:20].sum() / nrel)
    return {k: np.array(v) for k, v in m.items()}

def run(tok, secs, qs, mode):
    st = [tok(t) for t in secs]; qt = [tok(t) for t in qs]
    out = []
    if mode == 'section':
        bm = BM25(st); out = [np.argsort(-bm.scores(q), kind='stable') for q in qt]
    elif mode == 'article':   # butun maqola indekslanadi, maqola ichidagi bo'limlar tartibi saqlanadi
        at = [[] for _ in arts]
        for i, t in enumerate(st): at[sec_art[i]] += t
        bm = BM25(at)
        for q in qt:
            sa = bm.scores(q); order = np.argsort(-sa, kind='stable')
            out.append(np.concatenate([np.where(sec_art == a)[0] for a in order]))
    elif mode.startswith('hier'):  # bo'lim + maqola balli birlashtiriladi
        lam = float(mode.split(':')[1])
        at = [[] for _ in arts]
        for i, t in enumerate(st): at[sec_art[i]] += t
        bs, ba = BM25(st), BM25(at)
        for q in qt:
            s = lam * minmax(bs.scores(q)) + (1 - lam) * minmax(ba.scores(q))[sec_art]
            out.append(np.argsort(-s, kind='stable'))
    return out

if __name__ == '__main__':
    toks = {'raw': tok_raw, 'uznorm': tok_norm, 'uznorm+stem': make_tok_stem()}
    R = {}
    for mixed in [False, True]:
        secs, qs = collection(mixed)
        for tn, tok in toks.items():
            for mode in ['article', 'section', 'hier:0.5']:
                t0 = time.time(); res = evaluate(run(tok, secs, qs, mode))
                key = f"{'mixed' if mixed else 'L95'}|{tn}|{mode}"
                R[key] = {k: round(100 * v.mean(), 1) for k, v in res.items()}
                os.makedirs('runs', exist_ok=True); np.save(f"runs/{key.replace('|','__').replace(':','_').replace('+','_')}.npy", np.stack([res['nDCG@10'], res['MRR'], res['S@10']]))
                print(key, R[key], f"{time.time()-t0:.1f}s", flush=True)
    json.dump(R, open('results_bm25.json', 'w'), indent=1)
