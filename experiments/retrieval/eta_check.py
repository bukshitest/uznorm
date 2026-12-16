# -*- coding: utf-8 -*-
"""eta_estimate.py ni tekshirish: QH dev sarlavhalariga maʼlum xatolar kiritiladi va baholovchi ularni qanchalik topishi oʻlchanadi.
Matni oʻzgarmagan soʻrovlar (masalan, apostrofi yoʻq sarlavhadan apostrof olib tashlash) toza deb sanaladi."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import random, json, collections
from ir_exp3 import QH, SPL
from dense_all import APO, RUKB, typos
import eta_estimate as ee
r = random.Random(3); data = []
for i in SPL['QH'][0]:
    t = QH[i]['text']; u = r.random()
    if u < 0.5: data.append((t[r.choice(['L95', 'Kir'])], 'clean', True))
    elif u < 0.65: q = APO.sub('', t['L95']); data.append((q, 'apos', q != t['L95']))
    elif u < 0.8: q = t['Kir'].translate(RUKB); data.append((q, 'rukb', q != t['Kir']))
    else: q = typos(t['L95'], 0.3, r); data.append((q, 'typo', q != t['L95']))
V = ee.build_vocab('sections_v.json', None); T = ee.Typo(V); conf = collections.Counter()
for q, tr, ch in data:
    tr = tr if ch else 'clean'
    _, lab = ee.classify(q, V, T); e = [x for x in lab if x in ('apos', 'rukb', 'typo')]
    conf[f"{tr}->{collections.Counter(e).most_common(1)[0][0] if e else 'clean'}"] += 1
err = {k: v for k, v in conf.items() if not k.startswith('clean')}
n_err = sum(err.values()); hit = sum(v for k, v in err.items() if k.split('->')[0] == k.split('->')[1])
fp = sum(v for k, v in conf.items() if k.startswith('clean->') and k != 'clean->clean')
res = {'n': len(data), 'confusion': dict(sorted(conf.items())), 'changed_queries': n_err, 'correct_type': hit, 'false_positive_on_clean': fp}
json.dump(res, open('results_eta_check.json', 'w'), indent=1, ensure_ascii=False); print(res)
