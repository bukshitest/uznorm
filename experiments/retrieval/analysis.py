# -*- coding: utf-8 -*-
"""Soʻrov uzunligi boʻyicha tahlil, xatolar tahlili, toʻplam statistikasi (leksik tizimlar, test qismi)."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import json, collections, numpy as np, statistics as st
from ir_exp3 import *
out = {}
# --- toʻplam statistikasi
sl = [len(split(s['v']['L95'])[1].split()) for s in S]
out['stats'] = {'articles': len(arts), 'sections': N, 'words': sum(sl), 'sec_len_median': st.median(sl), 'sec_len_p10': float(np.percentile(sl, 10)), 'sec_len_p90': float(np.percentile(sl, 90)),
                'secs_per_article_median': st.median(collections.Counter(s['article'] for s in S).values()),
                'QT_n': len(QT), 'QT_len_median': st.median(len(q['text']['L95'].split()) for q in QT),
                'QH_n': len(QH), 'QH_len_median': st.median(len(q['text']['L95'].split()) for q in QH)}
mix_s = collections.Counter(art_script[s['article']] for s in S); out['stats']['mixed_section_scripts'] = dict(mix_s)
out['stats']['QH_mixed_query_scripts'] = dict(collections.Counter(q['script'] for q in QH))
# --- soʻrov uzunligi boʻyicha (QH, aralash, test)
TEST = SPL['QH'][1]; sys_ = {'raw': ('raw', 1.0), 'N′': ('N′', 1.0), 'S*': ('N′+char3-5', 0.7)}
res = {k: evaluate(lex('QH', True, tk, lam), 'QH')['MRR'] for k, (tk, lam) in sys_.items()}
L = np.array([len(QH[i]['text']['L95'].split()) for i in range(len(QH))])
buck = {'2': L == 2, '3': L == 3, '4': L == 4, '5+': L >= 5}
out['by_len_QH_mixed'] = {b: {'n': int(m[TEST].sum()), **{k: round(100 * v[TEST][m[TEST]].mean(), 1) for k, v in res.items()}} for b, m in buck.items()}
# QT uzunlik (tertil)
resT = {k: evaluate(lex('QT', True, tk, lam), 'QT')['MRR'] for k, (tk, lam) in sys_.items()}
LT = np.array([len(q['text']['L95'].split()) for q in QT]); TT = SPL['QT'][1]; t1, t2 = np.percentile(LT[TT], [33.3, 66.7])
bT = {f'≤{int(t1)}': LT <= t1, f'{int(t1)+1}–{int(t2)}': (LT > t1) & (LT <= t2), f'>{int(t2)}': LT > t2}
out['by_len_QT_mixed'] = {b: {'n': int(m[TT].sum()), **{k: round(100 * v[TT][m[TT]].mean(), 1) for k, v in resT.items()}} for b, m in bT.items()}
# --- yozuv juftligi boʻyicha (QH aralash test): soʻrov yozuvi == boʻlim yozuvi?
same = np.array([q['script'] == art_script[S[list(q['rel'])[0]]['article']] for q in QH])
out['QH_mixed_same_vs_cross'] = {nm: {'n': int(m[TEST].sum()), **{k: round(100 * v[TEST][m[TEST]].mean(), 1) for k, v in res.items()}}
                                  for nm, m in {'same script': same, 'different script': ~same}.items()}
# --- xatolar tahlili: S* topa olmagan (rank>10) QH aralash test soʻrovlari
sc = lex('QH', True, 'N′+char3-5', 0.7); fails = []
for i in TEST:
    o = np.argsort(-sc[i], kind='stable'); r = int(np.where(o == list(QH[i]['rel'])[0])[0][0]) + 1
    if r > 10:
        top = o[0]; fails.append({'q': QH[i]['text'][QH[i]['script']], 'q_L95': QH[i]['text']['L95'], 'rank': r,
                                  'rel_article': S[list(QH[i]['rel'])[0]]['article'], 'top_heading': split(S[top]['v']['L95'])[0],
                                  'top_article': S[top]['article'], 'same_article': S[top]['article'] == S[list(QH[i]['rel'])[0]]['article']})
out['fail_n'] = len(fails); out['fail_same_article_share'] = round(100 * np.mean([f['same_article'] for f in fails]), 1)
out['fail_examples'] = fails[:40]
json.dump(out, open('results_analysis.json', 'w'), indent=1, ensure_ascii=False)
for k in ['stats', 'by_len_QH_mixed', 'by_len_QT_mixed', 'QH_mixed_same_vs_cross', 'fail_n', 'fail_same_article_share']: print(k, out[k])
for f in fails[:25]: print(f['rank'], '|', f['q_L95'], '| top:', f['top_heading'], '|', f['same_article'])
