# -*- coding: utf-8 -*-
"""Ikkinchi bosqich: gibrid (S* + enkoder, RRF) natijasining top-K boʻlimlarini cross-encoder bilan qayta tartiblash.
Ishga tushirish: python rerank.py --enc intfloat/multilingual-e5-base --ce BAAI/bge-reranker-v2-m3 --k 30 [--fake]"""
import os, json, time, argparse, numpy as np
from ir_exp3 import *
from dense_all import embed, STEncoder, FakeEncoder, canon
import dense_all

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--enc', default='intfloat/multilingual-e5-base'); ap.add_argument('--ce', default='BAAI/bge-reranker-v2-m3')
    ap.add_argument('--k', type=int, default=30); ap.add_argument('--fake', action='store_true'); a = ap.parse_args()
    enc_tag = 'FAKE-lsa-char' if a.fake else a.enc; enc = FakeEncoder() if a.fake else STEncoder(a.enc)
    if not a.fake:
        from sentence_transformers import CrossEncoder; ce = CrossEncoder(a.ce, max_length=512)
    OUTF = 'results_dense_FAKE.json' if a.fake else 'results_dense.json'; R = json.load(open(OUTF)) if os.path.exists(OUTF) else {}
    tag = f"rerank|{a.ce}|{enc_tag}|k={a.k}"; R[tag] = {}
    for qset in ['QT', 'QH']:
        DEV, TEST = SPL[qset]
        for mixed in [False, True]:
            key = f"{qset}|{'mixed' if mixed else 'L95'}|canon"
            D, Qv, _ = embed(enc, enc_tag, qset, mixed, True); lexS = lex(qset, mixed, 'N′+char3-5', 0.7)
            hyb = [rrf(x, D @ q) for x, q in zip(lexS, Qv)]
            docs, qs = [canon(x) for x in section_texts(qset, mixed)], [canon(x) for x in qtexts(qset, mixed)]
            out = []; t0 = time.time()
            for qi in TEST:
                s = hyb[qi].copy(); top = np.argsort(-s)[:a.k]
                if a.fake: cs = -np.arange(a.k, dtype=float)
                else: cs = np.asarray(ce.predict([(qs[qi], docs[j]) for j in top]))
                new = s.copy(); new[top] = 1e6 + (cs - cs.min()) / (np.ptp(cs) + 1e-9); out.append(new)
            t = time.time() - t0
            full = [np.zeros(N) for _ in QS[qset]]
            for qi, v in zip(TEST, out): full[qi] = v
            rr = evaluate(full, qset); rh = evaluate(hyb, qset)
            R[tag][key] = {'rerank': mean(rr, TEST), 'hybrid': mean(rh, TEST), 'p': round(perm(rr['MRR'][TEST], rh['MRR'][TEST]), 4),
                           'ms_per_query': round(1000 * t / len(TEST), 1)}
            print(tag, key, R[tag][key], flush=True)
            json.dump(R, open(OUTF, 'w'), indent=1, ensure_ascii=False)
