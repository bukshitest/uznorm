# -*- coding: utf-8 -*-
"""Belgi n-grammli yashirin semantik model (char-LSA): TF-IDF (char_wb 3–4) + SVD, faqat indekslanayotgan toʻplamning oʻzida oʻqitiladi.
Asl matn va kanonik matn φ bilan; S* bilan CC (α dev da) va RRF birlashtirish."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import json, numpy as np
from ir_exp3 import *
from dense_all import canon
R = json.load(open('results_lex3.json')); R['charlsa'] = {}
def charlsa(qset, mixed, use_canon, dim=256):
    d, q = section_texts(qset, mixed), qtexts(qset, mixed)
    if use_canon: d, q = [canon(x) for x in d], [canon(x) for x in q]
    v = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 4), min_df=2, sublinear_tf=True, lowercase=True); X = v.fit_transform(d)
    svd = TruncatedSVD(dim, random_state=0); D = svd.fit_transform(X); D /= np.linalg.norm(D, axis=1, keepdims=True) + 1e-9
    Qm = svd.transform(v.transform(q)); Qm /= np.linalg.norm(Qm, axis=1, keepdims=True) + 1e-9
    return [D @ x for x in Qm]
for qset in ['QT', 'QH']:
    DEV, TEST = SPL[qset]
    for mixed in [False, True]:
        lexS = lex(qset, mixed, 'N′+char3-5', 0.7); rl = evaluate(lexS, qset)
        for use_canon in ([False, True] if mixed else [False]):
            key = f"{qset}|{'mixed' if mixed else 'L95'}|{'canon' if use_canon else 'orig'}"
            L = charlsa(qset, mixed, use_canon); rd = evaluate(L, qset)
            al = max(((mean(evaluate([x * minmax(b) + (1 - x) * minmax(a) for a, b in zip(lexS, L)], qset), DEV)['MRR'], x) for x in [.1, .2, .3, .4, .5, .6]))[1]
            rc = evaluate([al * minmax(b) + (1 - al) * minmax(a) for a, b in zip(lexS, L)], qset)
            rr = evaluate([rrf(a, b) for a, b in zip(lexS, L)], qset)
            R['charlsa'][key] = {'charlsa': {**mean(rd, TEST), 'CI_MRR': boot(rd['MRR'][TEST])}, 'cc': {**mean(rc, TEST), 'alpha': al, 'CI_MRR': boot(rc['MRR'][TEST])},
                                 'rrf': mean(rr, TEST), 'S*': mean(rl, TEST),
                                 'p_cc_vs_S*': round(perm(rc['MRR'][TEST], rl['MRR'][TEST]), 4), 'p_rrf_vs_S*': round(perm(rr['MRR'][TEST], rl['MRR'][TEST]), 4)}
            x = R['charlsa'][key]; print(key, 'charLSA', x['charlsa']['MRR'], 'S*', x['S*']['MRR'], 'CC', x['cc']['MRR'], x['cc']['alpha'], x['cc']['CI_MRR'], 'p', x['p_cc_vs_S*'], '| RRF', x['rrf']['MRR'], x['p_rrf_vs_S*'], flush=True)
json.dump(R, open('results_lex3.json', 'w'), indent=1, ensure_ascii=False)
