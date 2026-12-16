# -*- coding: utf-8 -*-
"""Real foydalanuvchi xatolariga chidamlilik (QH va QT test soʻrovlari, toʻplam — bitta yozuv, lotin-1995):
 A) apostrofsiz terish: oʻ→o, gʻ→g, tutuq olib tashlanadi;
 B) rus klaviaturasida kirill: soʻrov kirillga oʻgirilib, ў→у, қ→к, ғ→г, ҳ→х (toʻplam lotin-1995);
 C) tasodifiy imlo xatolari: har soʻzda p ehtimol bilan bitta tahrir (oʻchirish, almashtirish, qoʻshni harflarni almashtirish)."""
import json, random, re, numpy as np
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from ir_exp3 import *
import ir_exp3
_cache = ir_exp3._cache
APO = re.compile(r"[ʻʼ'‘’`]")
def no_apos(t): return APO.sub("", t)
RUKB = str.maketrans({'ў': 'у', 'Ў': 'У', 'қ': 'к', 'Қ': 'К', 'ғ': 'г', 'Ғ': 'Г', 'ҳ': 'х', 'Ҳ': 'Х'})
def ru_kb(t): return t.translate(RUKB)
ALPH = 'abdefghijklmnopqrstuvxyz'
def typos(t, p, seed):
    r = random.Random(int(seed)); out = []
    for w in t.split(' '):
        if len(w) > 3 and w.isalpha() and r.random() < p:
            i = r.randrange(1, len(w) - 1); op = r.choice('dst')
            if op == 'd': w = w[:i] + w[i + 1:]
            elif op == 's': w = w[:i] + r.choice(ALPH) + w[i + 1:]
            else: w = w[:i - 1] + w[i] + w[i - 1] + w[i + 1:]
        out.append(w)
    return ' '.join(out)
SYS = {'BM25 raw': ('raw', 1.0), 'BM25 + N′': ('N′', 1.0), 'N′ + UzMorphAnalyser': ('N′+stem', 1.0), 'S*': ('N′+char3-5', 0.7)}
def run(qset, qmod):
    TEST = SPL[qset][1]; out = {}
    for name, (tk, lam) in SYS.items():
        key = (qset, False, tk, 1.2, 0.75)
        if key not in _cache: lex(qset, False, tk, lam)
        bs, ba, _ = _cache[key]; mrr = []
        for i in TEST:
            q = qmod(i); qt = TOK[tk](q); s = bs.scores(qt)
            if lam < 1: s = lam * minmax(s) + (1 - lam) * minmax(ba.scores(qt))[sec_art]
            mrr.append(metrics(np.argsort(-s, kind='stable'), QS[qset][i]['rel'])['MRR'])
        out[name] = np.array(mrr)
    return out
R = {}
for qset in ['QH', 'QT']:
    Q_ = QS[qset]; R[qset] = {}
    conds = {'clean': lambda i: Q_[i]['text']['L95'],
             'no apostrophes': lambda i: no_apos(Q_[i]['text']['L95']),
             'Cyrillic, Uzbek keyboard': lambda i: Q_[i]['text']['Kir'],
             'Cyrillic, Russian keyboard': lambda i: ru_kb(Q_[i]['text']['Kir']),
             'typos, p = 0.1': lambda i: typos(Q_[i]['text']['L95'], 0.1, i),
             'typos, p = 0.2': lambda i: typos(Q_[i]['text']['L95'], 0.2, i)}
    TEST = SPL[qset][1]
    aff = {'no apostrophes': [i for i in TEST if APO.search(Q_[i]['text']['L95'])],
           'Cyrillic, Russian keyboard': [i for i in TEST if re.search('[ўқғҳЎҚҒҲ]', Q_[i]['text']['Kir'])]}
    base = None
    for c, fn in conds.items():
        res = run(qset, fn)
        if c == 'clean': base = res
        R[qset][c] = {k: round(100 * v.mean(), 1) for k, v in res.items()}
        R[qset][c]['p_S*_vs_N′'] = round(perm(res['S*'], res['BM25 + N′']), 4)
        R[qset][c]['drop_vs_clean'] = {k: round(100 * (res[k].mean() - base[k].mean()), 1) for k in res}
        print(qset, c, R[qset][c], flush=True)
    R[qset]['affected_share'] = {k: round(100 * len(v) / len(TEST), 1) for k, v in aff.items()}
json.dump(R, open('results_robust.json', 'w'), indent=1, ensure_ascii=False)
print(R['QH']['affected_share'], R['QT']['affected_share'])
# --- faqat xato taʼsir qilgan soʻrovlarda (QH)
Q_ = QS['QH']; TEST = list(SPL['QH'][1])
aff = {'no apostrophes': [i for i in TEST if APO.search(Q_[i]['text']['L95'])],
       'Cyrillic, Russian keyboard': [i for i in TEST if re.search('[ўқғҳЎҚҒҲ]', Q_[i]['text']['Kir'])]}
def run_idx(qmod, idx):
    out = {}
    for name, (tk, lam) in SYS.items():
        bs, ba, _ = _cache[('QH', False, tk, 1.2, 0.75)]; m = []
        for i in idx:
            qt = TOK[tk](qmod(i)); s = bs.scores(qt)
            if lam < 1: s = lam * minmax(s) + (1 - lam) * minmax(ba.scores(qt))[sec_art]
            m.append(metrics(np.argsort(-s, kind='stable'), Q_[i]['rel'])['MRR'])
        out[name] = np.array(m)
    return out
R['QH_affected'] = {}
for c, (fn0, fn1) in {'no apostrophes': (lambda i: Q_[i]['text']['L95'], lambda i: no_apos(Q_[i]['text']['L95'])),
                      'Cyrillic, Russian keyboard': (lambda i: Q_[i]['text']['Kir'], lambda i: ru_kb(Q_[i]['text']['Kir']))}.items():
    a, b = run_idx(fn0, aff[c]), run_idx(fn1, aff[c])
    R['QH_affected'][c] = {'n': len(aff[c]), 'before': {k: round(100 * v.mean(), 1) for k, v in a.items()},
                           'after': {k: round(100 * v.mean(), 1) for k, v in b.items()},
                           'p_S*_vs_N′_after': round(perm(b['S*'], b['BM25 + N′']), 4)}
    print(c, R['QH_affected'][c])
json.dump(R, open('results_robust.json', 'w'), indent=1, ensure_ascii=False)
