import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import json, time, numpy as np
from uzir import *
from ir_exp import S, Q, arts, sec_art, art_script, q_script, evaluate
from ir_exp2 import DEV, TEST, ranks, sub, mean, perm_test
R = {}
st = make_tok_stem()
for mixed in [False, True]:
    sc = 'mixed' if mixed else 'L95'
    a = evaluate(ranks(tok_norm, mixed, 1, 0.7)); b = evaluate(ranks(st, mixed, 1, 0.7)); c = evaluate(ranks(tok_raw, mixed, 1, 0.7))
    R[sc + '|stem'] = mean(sub(b, TEST)); R[sc + '|norm'] = mean(sub(a, TEST)); R[sc+'|raw_hier']=mean(sub(c,TEST))
    R[sc + '|p stem vs norm MRR'] = perm_test(b['MRR'][TEST], a['MRR'][TEST])
    if mixed:
        for s in ['L95', 'Kir', 'L26']:
            idx = np.array([i for i in TEST if q_script[i] == s])
            r0 = evaluate(ranks(tok_raw, True, 1, 1.0)); 
            R[f'mixed|qscript={s}|n'] = len(idx)
            R[f'mixed|qscript={s}|raw_section MRR'] = round(100 * r0['MRR'][idx].mean(), 1)
            R[f'mixed|qscript={s}|uznorm_section MRR'] = round(100 * evaluate(ranks(tok_norm, True, 1, 1.0))['MRR'][idx].mean(), 1)
# match share: fraction of test queries whose relevant article is in the same script as query
same = [art_script[Q[i]['article']] == q_script[i] for i in TEST]; R['mixed|same_script_share'] = round(100*np.mean(same),1)
# timing
from ir_exp2 import texts
_, qs, scf = texts(True)
t0 = time.time(); stoks = [tok_norm(s['v'][scf(s)]) for s in S]; t1 = time.time(); bm = BM25(stoks); t2 = time.time()
for q in qs: bm.scores(tok_norm(q))
t3 = time.time()
R['time'] = {'norm_tokenize_sections_s': round(t1-t0,2), 'index_build_s': round(t2-t1,3), 'query_ms': round(1000*(t3-t2)/len(qs),2),
             'tokens': sum(map(len, stoks)), 'vocab': len(bm.vocab)}
rawv = BM25([tok_raw(s['v'][scf(s)]) for s in S]); R['time']['vocab_raw_mixed'] = len(rawv.vocab)
print(json.dumps(R, indent=1)); json.dump(R, open('results_extra.json', 'w'), indent=1)
