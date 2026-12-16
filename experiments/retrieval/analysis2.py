import json, re, numpy as np
from ir_exp3 import *
A = json.load(open('results_analysis.json'))
TEST = SPL['QH'][1]
same = np.array([q['script'] == art_script[S[list(q['rel'])[0]]['article']] for q in QH])
raw = evaluate(lex('QH', True, 'raw', 1.0), 'QH')['MRR']; nn = evaluate(lex('QH', True, 'N′', 1.0), 'QH')['MRR']; ss = evaluate(lex('QH', True, 'N′+char3-5', 0.7), 'QH')['MRR']
m = same[TEST]; A['p_same_script_raw_vs_N′'] = round(perm(nn[TEST][m], raw[TEST][m]), 4); A['p_same_script_raw_vs_S*'] = round(perm(ss[TEST][m], raw[TEST][m]), 4)
# barcha xatolar (rank>10) toifalari
sc = lex('QH', True, 'N′+char3-5', 0.7); cats = collections.Counter(); ex = collections.defaultdict(list)
for i in TEST:
    o = np.argsort(-sc[i], kind='stable'); rel = list(QH[i]['rel'])[0]; r = int(np.where(o == rel)[0][0]) + 1
    if r <= 10: continue
    q = QH[i]['text']['L95']; letters = tok_norm(q)
    if re.search(r"[|&?=<>!{}\[\]()+*/%.$#@]{1,}", q) and len(letters) <= 2: c = 'symbols'
    elif any(S[o[k]]['article'] == S[rel]['article'] for k in range(10)): c = 'same article in top 10'
    else: c = 'vocabulary gap'
    cats[c] += 1; ex[c].append(q)
A['fail_categories'] = dict(cats); A['fail_cat_examples'] = {k: v[:8] for k, v in ex.items()}
print(A['p_same_script_raw_vs_N′'], A['p_same_script_raw_vs_S*'], dict(cats)); print({k: v[:6] for k, v in ex.items()})
json.dump(A, open('results_analysis.json', 'w'), indent=1, ensure_ascii=False)
