# -*- coding: utf-8 -*-
"""uzir: o'zbek o'quv materiallarida bo'lim darajasida qidiruv (BM25, ierarxik birlashtirish, gibrid)."""
import re, math, numpy as np
from collections import Counter
from scipy import sparse
import uznorm

WORD = re.compile(r"\w+(?:[ʻʼ'‘’`]\w+)*", re.U)
def tok_raw(t): return [w.lower() for w in WORD.findall(t)]
def tok_norm(t): return [w for w in uznorm.normalize(t) if any(c.isalnum() for c in w)]
_stem_cache = {}
def make_tok_stem():
    from UzMorphAnalyser import UzMorphAnalyser
    uma = UzMorphAnalyser()
    OK, TT = "ʻ", "ʼ"
    def st(w):
        if w not in _stem_cache:
            try: s = uma.stem(w.replace(OK, "'").replace(TT, "'")).replace("'", OK)
            except Exception: s = w
            _stem_cache[w] = s or w
        return _stem_cache[w]
    def tok(t):
        return [w for w in uznorm.normalize(t, stem=st) if any(c.isalnum() for c in w)]
    return tok

class BM25:
    def __init__(self, docs_tokens, k1=1.2, b=0.75):
        self.vocab = {}; rows, cols, vals = [], [], []
        for i, toks in enumerate(docs_tokens):
            for w, c in Counter(toks).items():
                j = self.vocab.setdefault(w, len(self.vocab)); rows.append(i); cols.append(j); vals.append(c)
        N = len(docs_tokens); tf = sparse.csr_matrix((vals, (rows, cols)), shape=(N, len(self.vocab)), dtype=np.float32)
        dl = np.asarray(tf.sum(1)).ravel(); avg = dl.mean()
        df = np.bincount(tf.indices, minlength=len(self.vocab))
        self.idf = np.log(1 + (N - df + 0.5) / (df + 0.5)).astype(np.float32)
        tf = tf.tocoo(); denom = tf.data + k1 * (1 - b + b * dl[tf.row] / avg)
        w = tf.data * (k1 + 1) / denom * self.idf[tf.col]
        self.W = sparse.csc_matrix((w, (tf.row, tf.col)), shape=tf.shape)
    def scores(self, qtoks):
        idx = [self.vocab[w] for w in qtoks if w in self.vocab]
        if not idx: return np.zeros(self.W.shape[0], np.float32)
        q = np.bincount(idx, minlength=len(self.vocab)).astype(np.float32)
        return np.asarray(self.W @ q).ravel()

def minmax(x):
    lo, hi = x.min(), x.max(); return (x - lo) / (hi - lo) if hi > lo else np.zeros_like(x)
def rrf(*score_lists, k=60):
    out = 0
    for s in score_lists:
        r = np.empty(len(s)); r[np.argsort(-s, kind='stable')] = np.arange(1, len(s) + 1); out = out + 1 / (k + r)
    return out
