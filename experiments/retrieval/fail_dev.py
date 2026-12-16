# -*- coding: utf-8 -*-
"""Xato toifalari dev soʻrovlarida (qiyin manfiy dizaynining asosini testdan mustaqil tekshirish)."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import json, re, collections, numpy as np
from ir_exp3 import *
sc = lex('QH', True, 'N′+char3-5', 0.7); out = {}
for name, idx in [('dev', SPL['QH'][0]), ('test', SPL['QH'][1])]:
    cats = collections.Counter()
    for i in idx:
        o = np.argsort(-sc[i], kind='stable'); rel = list(QH[i]['rel'])[0]; r = int(np.where(o == rel)[0][0]) + 1
        if r <= 10: continue
        q = QH[i]['text']['L95']; letters = tok_norm(q)
        if re.search(r"[|&?=<>!{}\[\]()+*/%.$#@]{1,}", q) and len(letters) <= 2: c = 'symbols'
        elif any(S[o[k]]['article'] == S[rel]['article'] for k in range(10)): c = 'same article in top 10'
        else: c = 'vocabulary gap'
        cats[c] += 1
    out[name] = {'n_queries': int(len(idx)), 'failures': sum(cats.values()), **cats}
print(out); A = json.load(open('results_analysis.json')); A['fail_categories_dev_test'] = out; json.dump(A, open('results_analysis.json', 'w'), indent=1, ensure_ascii=False)
