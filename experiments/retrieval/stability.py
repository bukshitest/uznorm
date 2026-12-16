# -*- coding: utf-8 -*-
"""Barqarorlik: (a) 10 ta tasodifiy dev/test boʻlinishi (λ va boshqa tanlovlar har safar dev da qayta tanlanadi);
(b) 5 ta tasodifiy yozuv taqsimoti (aralash variant qayta tuziladi). Asosiy farqlar: N′−raw (aralash), boʻlim−fayl, S*−N′."""
import json, random, numpy as np, collections
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import ir_exp3 as X
from ir_exp3 import *
from uzir import BM25
def evalsys(qset, mixed):
    out = {}
    out['raw'] = evaluate(lex(qset, mixed, 'raw', 1.0), qset)['MRR']
    out['N′'] = evaluate(lex(qset, mixed, 'N′', 1.0), qset)['MRR']
    for lam in [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]:
        out[f'S*{lam}'] = evaluate(lex(qset, mixed, 'N′+char3-5', lam), qset)['MRR']
    st = [TOK['N′'](t) for t in section_texts(qset, mixed)]; at = [[] for _ in arts]
    for i, t in enumerate(st): at[sec_art[i]] += t
    ba = BM25(at); fm = []
    for q, Q_ in zip(qtexts(qset, mixed), QS[qset]):
        o = np.argsort(-ba.scores(TOK['N′'](q)), kind='stable'); order = np.concatenate([np.where(sec_art == a)[0] for a in o])
        fm.append(metrics(order, Q_['rel'])['MRR'])
    out['file'] = np.array(fm); return out
R = {'splits': {}, 'scripts': {}}
# (a) boʻlinishlar — joriy yozuv taqsimotida
for qset in ['QT', 'QH']:
    for mixed in [False, True]:
        E = evalsys(qset, mixed); n = len(QS[qset]); rows = collections.defaultdict(list)
        for seed in range(10):
            dev, test = X.dev_test(n, 100 + seed)
            lam = max([1.0, 0.9, 0.8, 0.7, 0.6, 0.5], key=lambda l: E[f'S*{l}'][dev].mean())
            rows['lambda'].append(lam)
            for k in ['raw', 'N′', 'file']: rows[k].append(100 * E[k][test].mean())
            rows['S*'].append(100 * E[f'S*{lam}'][test].mean())
            rows['p_S*_vs_N′'].append(perm(E[f'S*{lam}'][test], E['N′'][test], n=2000))
        key = f"{qset}|{'mixed' if mixed else 'L95'}"
        R['splits'][key] = {k: ([round(float(np.mean(v)), 1), round(float(np.std(v)), 1)] if k not in ('lambda', 'p_S*_vs_N′') else v) for k, v in rows.items()}
        R['splits'][key]['share_p<0.05'] = round(float(np.mean(np.array(rows['p_S*_vs_N′']) < 0.05)), 2)
        print(key, {k: v for k, v in R['splits'][key].items() if k != 'p_S*_vs_N′'}, flush=True)
# (b) yozuv taqsimotlari — asl test boʻlinishida
for qset in ['QT', 'QH']:
    rows = collections.defaultdict(list); TEST = SPL[qset][1]
    for seed in range(5):
        r = random.Random(5000 + seed)
        X.art_script.update({a: r.choice(SCR) for a in arts})
        for q in QS[qset]: q['script'] = r.choice(SCR)
        X._cache.clear(); E = evalsys(qset, True)
        for k in ['raw', 'N′', 'file']: rows[k].append(100 * E[k][TEST].mean())
        rows['S*'].append(100 * E['S*0.7'][TEST].mean())
    R['scripts'][qset] = {k: [round(float(np.mean(v)), 1), round(float(np.std(v)), 1), [round(x, 1) for x in v]] for k, v in rows.items()}
    print(qset, R['scripts'][qset], flush=True)
json.dump(R, open('results_stability.json', 'w'), indent=1, ensure_ascii=False)
