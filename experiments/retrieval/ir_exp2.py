# -*- coding: utf-8 -*-
"""BM25 tajribalari: dev/test bo'linishi, sarlavha vazni w, ierarxik lambda; test to'plamida statistik testlar."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import json, random, numpy as np
from uzir import *
from ir_exp import S, Q, arts, aidx, sec_art, art_script, q_script, evaluate
rng = np.random.RandomState(7); perm = rng.permutation(len(Q)); DEV, TEST = np.sort(perm[:len(Q)//2]), np.sort(perm[len(Q)//2:])

def texts(mixed):
    sc = lambda s: art_script[s['article']] if mixed else 'L95'
    return S, [q['v'][q_script[i] if mixed else 'L95'] for i, q in enumerate(Q)], sc

def ranks(tok, mixed, w=1, lam=1.0, level='section'):
    _, qs, sc = texts(mixed)
    st = []
    for s in S:
        v = s['v'][sc(s)]; head, body = v.split(' \n ', 1)
        st.append(tok(head) * w + tok(body))
    qt = [tok(q) for q in qs]
    at = [[] for _ in arts]
    for i, t in enumerate(st): at[sec_art[i]] += t
    bs, ba = BM25(st), BM25(at); out = []
    for q in qt:
        if level == 'article':
            o = np.argsort(-ba.scores(q), kind='stable'); out.append(np.concatenate([np.where(sec_art == a)[0] for a in o])); continue
        s = lam * minmax(bs.scores(q)) + (1 - lam) * minmax(ba.scores(q))[sec_art]
        out.append(np.argsort(-s, kind='stable'))
    return out

def sub(res, idx): return {k: v[idx] for k, v in res.items()}
def mean(res): return {k: round(100 * float(v.mean()), 1) for k, v in res.items()}
def perm_test(a, b, n=10000, seed=0):
    d = a - b; r = np.random.RandomState(seed); s = r.choice([-1, 1], size=(n, len(d)))
    return float(((np.abs((s * d).mean(1)) >= abs(d.mean()) - 1e-12).sum() + 1) / (n + 1))

if __name__ == '__main__':
    tokN = tok_norm; R = {'dev_grid': {}, 'test': {}, 'p': {}}
    best = None
    for w in [1, 2, 3]:
        for lam in [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]:
            m = mean(sub(evaluate(ranks(tokN, True, w, lam)), DEV)); R['dev_grid'][f'w{w}_l{lam}'] = m
            if best is None or m['MRR'] > best[0]: best = (m['MRR'], w, lam)
    _, W, L = best; print('dev best', best)
    cfg = {'B0 raw article': (tok_raw, 1, 1.0, 'article'), 'B1 raw section': (tok_raw, 1, 1.0, 'section'),
           'B2 uznorm article': (tokN, 1, 1.0, 'article'), 'B3 uznorm section': (tokN, 1, 1.0, 'section'),
           f'S uznorm section w={W} lam={L}': (tokN, W, L, 'section')}
    per = {}
    for mixed in [False, True]:
        for name, (tk, w, lam, lev) in cfg.items():
            res = sub(evaluate(ranks(tk, mixed, w, lam, lev)), TEST); key = ('mixed|' if mixed else 'L95|') + name
            per[key] = res; R['test'][key] = mean(res); print(key, R['test'][key])
    names = list(cfg)
    for sc in ['L95|', 'mixed|']:
        for a, b in [(names[4], names[3]), (names[3], names[1]), (names[3], names[2]), (names[4], names[1])]:
            for met in ['MRR', 'nDCG@10']:
                R['p'][f'{sc}{a} vs {b} [{met}]'] = round(perm_test(per[sc + a][met], per[sc + b][met]), 4)
    for k, v in R['p'].items(): print(k, v)
    R['split'] = {'dev': len(DEV), 'test': len(TEST), 'best': {'w': W, 'lam': L}}
    json.dump(R, open('results_bm25_v2.json', 'w'), indent=1, ensure_ascii=False)
