# -*- coding: utf-8 -*-
"""Dense, gibrid, moslashtirilgan enkoder va qayta tartiblovchi tajribalari (QT va QH, bitta va aralash yozuv).
Ishga tushirish:
    python dense_all.py                      # barcha modellar
    python dense_all.py --models intfloat/multilingual-e5-base
    python dense_all.py --fake               # internetsiz kodni tekshirish (LSA "enkoder"; natijalari maqolaga kirmaydi)
Natija: results_dense.json. Vektorlar emb/ papkasida keshlanadi."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import os, json, time, argparse, numpy as np
from ir_exp3 import *
from ir_exp3 import SPLG
import uznorm

MODELS = {'intfloat/multilingual-e5-small': ('query: ', 'passage: '), 'intfloat/multilingual-e5-base': ('query: ', 'passage: '),
          'intfloat/multilingual-e5-large': ('query: ', 'passage: '), 'BAAI/bge-m3': ('', ''),
          'sentence-transformers/LaBSE': ('', ''), 'sentence-transformers/paraphrase-multilingual-mpnet-base-v2': ('', '')}

def canon(t):
    u = uznorm.U(t); toks = uznorm.TOKEN.findall(u)
    conv = iter([uznorm.T(uznorm.A(w), s) for (w, s) in uznorm.H(uznorm.Q(toks))])
    return uznorm.TOKEN.sub(lambda m: next(conv), u)

class STEncoder:
    def __init__(self, name, path=None, max_len=512):
        """Barcha enkoderlar bir xil token byudjeti bilan (max_len = 512, model limiti kichik boʻlsa — oʻsha) ishlatiladi."""
        from sentence_transformers import SentenceTransformer
        self.m = SentenceTransformer(path or name); self.native = self.m.max_seq_length; self.m.max_seq_length = min(max_len, self.m.max_seq_length or max_len)
        self.qp, self.dp = MODELS.get(name, ('query: ', 'passage: ') if 'e5' in name else ('', ''))
    def config(self):
        import torch, sentence_transformers as st
        mods = [type(x).__name__ for x in self.m]; pool = [x.get_config_dict() for x in self.m if type(x).__name__ == 'Pooling']
        return {'max_seq_length_used': self.m.max_seq_length, 'native_max_seq_length': self.native, 'query_prefix': self.qp, 'passage_prefix': self.dp,
                'modules': mods, 'pooling': pool[0] if pool else None, 'normalize': True, 'device': str(self.m.device),
                'dtype': str(next(self.m.parameters()).dtype), 'torch': torch.__version__, 'sentence_transformers': st.__version__}
    def truncated_share(self, texts, query=False):
        tk = self.m.tokenizer; p = self.qp if query else self.dp
        L = [len(tk(p + t, add_special_tokens=True)['input_ids']) for t in texts]
        return round(100 * sum(x > self.m.max_seq_length for x in L) / len(L), 1)
    def enc(self, texts, query):
        p = self.qp if query else self.dp
        return self.m.encode([p + t for t in texts], batch_size=16 if not query else 64, normalize_embeddings=True, show_progress_bar=not query)

class FakeEncoder:  # faqat kodni tekshirish uchun
    def __init__(self, *a):
        self.vec = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 4), min_df=2, sublinear_tf=True)
        self.vec.fit([s['v'][sc] for s in S for sc in SCR]); self.svd = TruncatedSVD(128, random_state=0).fit(self.vec.transform([s['v']['L95'] for s in S]))
    def enc(self, texts, query):
        X = self.svd.transform(self.vec.transform(texts)); return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)

def texts_for(qset, mixed, use_canon):
    d = section_texts(qset, mixed); q = qtexts(qset, mixed)
    if use_canon: d, q = [canon(x) for x in d], [canon(x) for x in q]
    return d, q

def embed(enc, tag, qset, mixed, use_canon):
    os.makedirs('emb', exist_ok=True)
    f = f"emb/{tag.replace('/', '__')}__{qset}__{'mixed' if mixed else 'L95'}__{'canon' if use_canon else 'orig'}.npz"
    if os.path.exists(f):
        z = np.load(f); return z['D'], z['Qv'], float(z['t'])
    d, q = texts_for(qset, mixed, use_canon); t0 = time.time()
    D = enc.enc(d, False); Qv = enc.enc(q, True); t = time.time() - t0
    np.savez(f, D=D, Qv=Qv, t=t); return D, Qv, t

def run_model(enc, tag, R, splits=('random', 'grouped')):
    """random: asosiy soʻrov boʻlinishi (dev/test); grouped: maqola boʻyicha guruhlangan (val/test maqolalari, kalitlar 'G|' bilan).
    CC vazni α har doim shu boʻlinishning dev/val qismida tanlanadi."""
    R[tag] = R.get(tag, {})
    for sp in splits:
        _run_split(enc, tag, R, sp)

def _run_split(enc, tag, R, sp):
    for qset in ['QT', 'QH']:
        DEV, TEST = (SPL if sp == 'random' else SPLG)[qset]
        for mixed in [False, True]:
            lexS = lex(qset, mixed, 'N′+char3-5', 0.7)
            for use_canon in ([False, True] if mixed else [False]):
                key = ('' if sp == 'random' else 'G|') + f"{qset}|{'mixed' if mixed else 'L95'}|{'canon' if use_canon else 'orig'}"
                D, Qv, t = embed(enc, tag, qset, mixed, use_canon)
                den = [D @ q for q in Qv]; rd = evaluate(den, qset)
                rr = evaluate([rrf(a, b) for a, b in zip(lexS, den)], qset)
                al = max(((mean(evaluate([x * minmax(b) + (1 - x) * minmax(a) for a, b in zip(lexS, den)], qset), DEV)['MRR'], x)
                          for x in [.2, .3, .4, .5, .6, .7, .8]))[1]
                rc = evaluate([al * minmax(b) + (1 - al) * minmax(a) for a, b in zip(lexS, den)], qset)
                rl = evaluate(lexS, qset)
                R[tag][key] = {'dense': {**mean(rd, TEST), 'CI_MRR': boot(rd['MRR'][TEST])},
                               'hybrid_rrf': {**mean(rr, TEST), 'CI_MRR': boot(rr['MRR'][TEST])},
                               'hybrid_cc': {**mean(rc, TEST), 'alpha': al, 'CI_MRR': boot(rc['MRR'][TEST])},
                               'p_dense_vs_S*': round(perm(rd['MRR'][TEST], rl['MRR'][TEST]), 4),
                               'p_rrf_vs_S*': round(perm(rr['MRR'][TEST], rl['MRR'][TEST]), 4),
                               'p_cc_vs_S*': round(perm(rc['MRR'][TEST], rl['MRR'][TEST]), 4),
                               'p_cc_vs_dense': round(perm(rc['MRR'][TEST], rd['MRR'][TEST]), 4),
                               'encode_s': round(t, 1), 'n_sections': len(D), 'n_test': int(len(TEST)), 'n_dev': int(len(DEV))}
                print(tag, key, 'dense', R[tag][key]['dense']['MRR'], 'RRF', R[tag][key]['hybrid_rrf']['MRR'], 'CC', R[tag][key]['hybrid_cc']['MRR'], flush=True)
                json.dump(R, open(OUTF, 'w'), indent=1, ensure_ascii=False)

import re, random
APO = re.compile(r"[ʻʼ'‘’`]")
RUKB = str.maketrans({'ў': 'у', 'Ў': 'У', 'қ': 'к', 'Қ': 'К', 'ғ': 'г', 'Ғ': 'Г', 'ҳ': 'х', 'Ҳ': 'Х'})
ALPH = 'abdefghijklmnopqrstuvxyz'
def typos(t, p, r):
    out = []
    for w in t.split(' '):
        if len(w) > 3 and w.isalpha() and r.random() < p:
            i = r.randrange(1, len(w) - 1); op = r.choice('dst')
            w = w[:i] + w[i + 1:] if op == 'd' else (w[:i] + r.choice(ALPH) + w[i + 1:] if op == 's' else w[:i - 1] + w[i] + w[i - 1] + w[i + 1:])
        out.append(w)
    return ' '.join(out)

def eval_noise(enc, tag, R, split='random'):
    """Kiritish xatolarida QH test (toʻplam lotin-1995, φ). split='grouped' — maqola boʻyicha guruhlangan test."""
    TEST = (SPL if split == 'random' else SPLG)['QH'][1]; D, _, _ = embed(enc, tag, 'QH', False, True)
    conds = {'clean': lambda i: QH[i]['text']['L95'], 'no apostrophes': lambda i: APO.sub('', QH[i]['text']['L95']),
             'Cyrillic, Uzbek keyboard': lambda i: QH[i]['text']['Kir'],
             'Cyrillic, Russian keyboard': lambda i: QH[i]['text']['Kir'].translate(RUKB),
             'typos, p = 0.2': lambda i: typos(QH[i]['text']['L95'], 0.2, random.Random(int(i)))}
    out = {}
    for c, fn in conds.items():
        Qv = enc.enc([canon(fn(i)) for i in TEST], True); m = []
        for qv, i in zip(Qv, TEST): m.append(metrics(np.argsort(-(D @ qv), kind='stable'), QH[i]['rel'])['MRR'])
        out[c] = round(100 * float(np.mean(m)), 1)
    R.setdefault('_noise' if split == 'random' else '_noise_G', {})[tag] = out; print(tag, 'noise', out, flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--models', nargs='*'); ap.add_argument('--fake', action='store_true'); a = ap.parse_args()
    OUTF = 'results_dense_FAKE.json' if a.fake else 'results_dense.json'
    R = json.load(open(OUTF)) if os.path.exists(OUTF) else {}
    if a.fake: run_model(FakeEncoder(), 'FAKE-lsa-char', R)
    else:
        for name in (a.models or list(MODELS)):
            enc = STEncoder(name); run_model(enc, name, R)
            R.setdefault('_config', {})[name] = {**enc.config(), 'truncated_sections_pct': enc.truncated_share([canon(x) for x in section_texts('QH', False)])}
            if 'e5' in name: eval_noise(enc, name, R); eval_noise(enc, name, R, 'grouped'); json.dump(R, open(OUTF, 'w'), indent=1, ensure_ascii=False)
