# -*- coding: utf-8 -*-
"""Boʻlim va soʻrovlarning kirill hamda yangi lotin variantlarini mustaqil `lotin-kirill` (npm) vositasi bilan yaratadi.
Talab: node, `npm install lotin-kirill` shu papkada. Natija: sections_v.json, queries_v.json"""
import json, subprocess
S = json.load(open('sections.json')); Q = [q for q in json.load(open('queries.json')) if len(q['text'].split()) >= 8]
texts = [s['heading'] + ' \n ' + s['text'] for s in S] + [q['text'] for q in Q]
json.dump(texts, open('_in.json', 'w'), ensure_ascii=False)
subprocess.run(['node', 'translit.mjs', '_in.json', '_out.json'], check=True)
o = json.load(open('_out.json'))
for i, s in enumerate(S): s['v'] = {'L95': texts[i], 'Kir': o[i]['kir'], 'L26': o[i]['l26']}
for j, q in enumerate(Q): k = len(S) + j; q['v'] = {'L95': texts[k], 'Kir': o[k]['kir'], 'L26': o[k]['l26']}
json.dump(S, open('sections_v.json', 'w'), ensure_ascii=False); json.dump(Q, open('queries_v.json', 'w'), ensure_ascii=False)
print(len(S), 'boʻlim,', len(Q), 'soʻrov')
