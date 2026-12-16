# -*- coding: utf-8 -*-
"""Hujjat darajasidagi indekslash (B0, B2) — ir_exp3 bilan bir xil soʻrov/boʻlinish/tokenlashda."""
import json, numpy as np
from ir_exp3 import *
R = json.load(open('results_lex3.json')); R['doclevel'] = {}
for qset in ['QT', 'QH']:
    DEV, TEST = SPL[qset]
    for mixed in [False, True]:
        sc = 'mixed' if mixed else 'L95'; out = {}
        for tk in ['raw', 'N′']:
            st = [TOK[tk](t) for t in section_texts(qset, mixed)]; at = [[] for _ in arts]
            for i, t in enumerate(st): at[sec_art[i]] += t
            ba = BM25(at); res = collections.defaultdict(list)
            for q, Q_ in zip(qtexts(qset, mixed), QS[qset]):
                o = np.argsort(-ba.scores(TOK[tk](q)), kind='stable'); order = np.concatenate([np.where(sec_art == a)[0] for a in o])
                for k, v in metrics(order, Q_['rel']).items(): res[k].append(v)
            res = {k: np.array(v) for k, v in res.items()}
            sec = evaluate(lex(qset, mixed, tk, 1.0), qset)
            out[tk] = {**mean(res, TEST), 'CI_MRR': boot(res['MRR'][TEST]), 'p_section_vs_doc(MRR)': round(perm(sec['MRR'][TEST], res['MRR'][TEST]), 4)}
        R['doclevel'][f'{qset}|{sc}'] = out; print(qset, sc, out)
json.dump(R, open('results_lex3.json', 'w'), indent=1, ensure_ascii=False)
