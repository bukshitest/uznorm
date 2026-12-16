# -*- coding: utf-8 -*-
"""Maʼlumot sizib chiqishini tekshirish (taqrizchi E02): 
1) QH: indekslangan matnlarda (barcha yozuv variantlari, boʻlim va fayl indekslari) test sarlavhasi alohida qator yoki sarlavha sifatida qolganmi;
   sarlavha matni oʻz boʻlimi matnida va boshqa boʻlimlarda tasodifan uchrash soni (normallashtirilgan, soʻz chegarasida).
2) QT: mashq soʻrovi matni indekslangan matnlarda toʻliq yoki 8 soʻzli boʻlaklar boʻyicha uchrashi.
3) Takroriy boʻlim matnlari."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import json, re, hashlib, collections, numpy as np
from ir_exp3 import *
def nrm(t): return ' '.join(tok_norm(t))
res = {}
# --- 1. QH
for mixed in [False, True]:
    docs = section_texts('QH', mixed); D = [nrm(d) for d in docs]
    raw_lines = [set(l.strip().lower() for l in d.split('\n')) for d in docs]
    own = other = line_hits = 0; ids = []
    for qi, q in enumerate(QH):
        i = list(q['rel'])[0]; h = nrm(q['text'][art_script[S[i]['article']] if mixed else 'L95'])
        if not h: continue
        pat = re.compile(r'(?:^| )' + re.escape(h) + r'(?: |$)')
        if pat.search(D[i]): own += 1
        if any(pat.search(D[j]) for j in range(N) if j != i and sec_art[j] == sec_art[i]): other += 1
        if q['text']['L95'].strip().lower() in raw_lines[i]: line_hits += 1; ids.append(qi)
    res[f'QH_{"mixed" if mixed else "L95"}'] = {'queries': len(QH), 'heading_phrase_in_own_text': own,
        'heading_phrase_in_sibling_text': other, 'heading_as_separate_line_in_own_text': line_hits}
# heading field check: section_texts QH uses body only
# --- 2. QT
docs = [nrm(d) for d in section_texts('QT', False)]; full = 0; sh_hits = []
grams = collections.defaultdict(set)
for k, d in enumerate(docs):
    w = d.split()
    for i in range(len(w) - 7): grams[' '.join(w[i:i + 8])].add(k)
for q in QT:
    t = nrm(q['text']['L95']); w = t.split()
    if t and any(t in d for d in docs): full += 1
    g = [' '.join(w[i:i + 8]) for i in range(len(w) - 7)]
    sh_hits.append(np.mean([x in grams for x in g]) if g else 0.0)
sh = np.array(sh_hits)
res['QT'] = {'queries': len(QT), 'query_fully_contained_in_a_section': full, 'mean_share_of_8gram_shingles_found': round(float(sh.mean()), 4),
             'queries_with_any_8gram_found': int((sh > 0).sum()), 'queries_with_over_50pct_8grams_found': int((sh > 0.5).sum())}
# --- 3. duplicates
hs = collections.Counter(hashlib.md5(nrm(split(s['v']['L95'])[1]).encode()).hexdigest() for s in S)
res['duplicate_section_bodies'] = sum(c - 1 for c in hs.values() if c > 1)
json.dump(res, open('results_leakage.json', 'w'), indent=1, ensure_ascii=False); print(json.dumps(res, indent=1, ensure_ascii=False))
