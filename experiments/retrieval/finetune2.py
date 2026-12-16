# -*- coding: utf-8 -*-
"""SNCA: tuzilma va oʻzbekcha kiritish xatolarini hisobga oluvchi kontrastiv moslashtirish.

Yoʻqotish (har bir paket uchun, s(a, b) = kosinus oʻxshashlik, τ = 0,05):
    L = L_ret + γ · L_cons
    L_ret  = −log exp(s(q̃_i, d_i⁺)/τ) / Σ_{c ∈ C} exp(s(q̃_i, c)/τ),
             C = paketdagi barcha musbat matnlar va barcha qiyin manfiylar (qoʻshni boʻlim matnlari)
    L_cons = −log exp(s(q̃_i, q_i)/τ) / Σ_j exp(s(q̃_i, q_j)/τ)
             q_i — toza sarlavhaning kanonik matni, q̃_i = η(q_i) — buzilgan varianti
η — oʻzbekcha kiritish xatolari modeli: apostrofni tushirish, kirill matnni rus klaviaturasida terish, imlo xatolari.
Ehtimollar standart holda taxminiy (p_noise = 0,5, turlar teng); haqiqiy soʻrovlar jurnalidan
eta_estimate.py bilan baholangan boʻlsa, --eta eta_params.json orqali beriladi.

Oʻqitishdan chiqariladi: QH test boʻlimlari va tekshiruv (validation) boʻlimlari (qolganining 10%).
Davr (epoch) soni tekshiruv toʻplamidagi MRR boʻyicha tanlanadi (eng yaxshi model saqlanadi).

Rejimlar va ablatsiyalar:
    python finetune2.py                     # toʻliq SNCA
    python finetune2.py --no-hard           # qiyin manfiysiz
    python finetune2.py --no-noise          # η siz (L_cons ham oʻchadi)
    python finetune2.py --no-cons           # L_cons siz
    python finetune2.py --ict               # taqqoslash usuli: Inverse Cloze Task (tasodifiy gap → qolgan matn)
    python finetune2.py --plain             # taqqoslash usuli: oddiy sarlavha–matn (qiyin manfiysiz, η siz), xuddi shu byudjet
    python finetune2.py --mode strict       # test maqolalari oʻqitishda umuman koʻrilmaydi, baholash maqola boʻyicha guruhlangan boʻlinishda
    python finetune2.py --seed 1            # boshqa urugʻ (natijalar 3 ta urugʻ boʻyicha oʻrtacha ± sd beriladi)
    python finetune2.py --tiny-test         # internetsiz, kichik tasodifiy model bilan kodni tekshirish
"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import os, re, json, random, argparse, math, collections, numpy as np
from ir_exp3 import *
from ir_exp3 import ART_TRAIN, ART_VAL, ART_TEST, SPLG
from dense_all import canon, MODELS, run_model, STEncoder, eval_noise
import dense_all

from snca_core import ETA_DEFAULT, corrupt, train as core_train

def eta(v, sc, r, P):
    """Sarlavhaning sc yozuvdagi variantini buzadi; apostrof turi lotin-1995, klaviatura turi kirill variantidan foydalanadi."""
    return corrupt(split(v[sc])[0], r, P, latin=split(v['L95'])[0], cyr=split(v['Kir'])[0])

def sentences(t):
    return [x.strip() for x in re.split(r'(?<=[.!?])\s+', t) if len(x.split()) >= 4]

def split_sections(mode='transductive', seed=0, val_frac=0.1):
    """transductive: QH test boʻlimlaridan boshqa barcha boʻlimlar (test maqolalarining qoʻshni boʻlimlari ham) oʻqitishda; 10% tekshiruv.
    strict: faqat oʻqitish maqolalari (ART_TRAIN) boʻlimlari oʻqitishda, tekshiruv — ART_VAL maqolalari boʻlimlari;
    test maqolalari (ART_TEST) hech qanday koʻrinishda ishlatilmaydi. Baholash SPLG boʻyicha."""
    if mode == 'strict':
        tr = {i for i in range(len(S)) if sec_art[i] in ART_TRAIN}; val = {i for i in range(len(S)) if sec_art[i] in ART_VAL}
        test = {i for i in range(len(S)) if sec_art[i] in ART_TEST}; return tr, val, test
    test = {list(QH[i]['rel'])[0] for i in SPL['QH'][1]}
    rest = [i for i in range(len(S)) if i not in test]
    r = random.Random(seed); r.shuffle(rest)
    nv = int(round(val_frac * len(rest)))
    return set(rest[nv:]), set(rest[:nv]), test

def build_examples(train, hard=True, noise=True, ict=False, P=ETA_DEFAULT, seed=0):
    """Har bir misol: dict(q=buzilgan soʻrov, qc=toza soʻrov, pos=musbat, neg=qiyin manfiy yoki None)."""
    r = random.Random(seed); by_art = collections.defaultdict(list)
    for i in train: by_art[S[i]['article']].append(i)
    ex = []; kinds = collections.Counter()
    for i in sorted(train):
        s = S[i]
        for sc in SCR:
            if r.random() >= 0.5: continue
            body = split(s['v'][sc])[1]
            if ict:
                ss = sentences(body)
                if len(ss) < 2: continue
                j = r.randrange(len(ss)); q = qc = ss[j]; pos = ' '.join(ss[:j] + ss[j + 1:])
            else:
                qc = split(s['v'][sc])[0]
                q, k = eta(s['v'], sc, r, P) if noise else (qc, 'clean'); kinds[k] += 1
                pos = body
            if not q.strip() or len(pos.split()) < 10: continue
            neg = None
            if hard and not ict:
                sib = [j for j in by_art[s['article']] if j != i]
                if sib: neg = canon(split(S[r.choice(sib)]['v'][r.choice(SCR)])[1])
            ex.append({'q': canon(q), 'qc': canon(qc), 'pos': canon(pos), 'neg': neg})
    r.shuffle(ex); return ex, dict(kinds)

def val_mrr(enc_fn, val):
    """Tekshiruv: val boʻlimlarining toza sarlavhalari (tasodifiy yozuv) → butun toʻplam (lotin-1995, φ, sarlavhalarsiz)."""
    r = random.Random(1); vl = sorted(val)
    docs = [canon(split(s['v']['L95'])[1]) for s in S]
    qs = [canon(split(S[i]['v'][r.choice(SCR)])[0]) for i in vl]
    D = enc_fn(docs, False); Q = enc_fn(qs, True); rr = []
    for qv, i in zip(Q, vl):
        rank = int((D @ qv > (D[i] @ qv)).sum()); rr.append(1 / (rank + 1) if rank < 10 else 0.0)
    return 100 * float(np.mean(rr))

def train(m, ex, qp, dp, epochs, gamma, use_cons, val, tag, seed=0):
    return core_train(m, ex, qp, dp, epochs, gamma, use_cons, lambda enc_fn: val_mrr(enc_fn, val), tag, seed=seed)

def tiny_model():
    """Internetsiz test: korpusdan WordPiece lugʻat va 2 qatlamli tasodifiy BERT."""
    from tokenizers import BertWordPieceTokenizer
    from transformers import BertConfig, BertModel, BertTokenizerFast
    from sentence_transformers import SentenceTransformer, models
    os.makedirs('_tiny', exist_ok=True); open('_tiny/c.txt', 'w').write('\n'.join(canon(s['v']['L95'])[:2000] for s in S))
    tk = BertWordPieceTokenizer(lowercase=True); tk.train(['_tiny/c.txt'], vocab_size=3000); tk.save_model('_tiny')
    BertTokenizerFast(vocab_file='_tiny/vocab.txt').save_pretrained('_tiny')
    BertModel(BertConfig(vocab_size=3000, hidden_size=64, num_hidden_layers=2, num_attention_heads=2, intermediate_size=128)).save_pretrained('_tiny')
    w = models.Transformer('_tiny', max_seq_length=64); return SentenceTransformer(modules=[w, models.Pooling(64, 'mean')], device='cpu')

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', default='intfloat/multilingual-e5-small'); ap.add_argument('--epochs', type=int, default=3)
    ap.add_argument('--gamma', type=float, default=0.5); ap.add_argument('--eta', help='eta_estimate.py natijasi (JSON)')
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--mode', choices=['transductive', 'strict'], default='transductive')
    for f in ['no-hard', 'no-noise', 'no-cons', 'ict', 'plain', 'tiny-test']: ap.add_argument('--' + f, action='store_true')
    a = ap.parse_args()
    if a.plain: a.no_hard = a.no_noise = True
    P = dict(ETA_DEFAULT); eta_src = 'assumed'
    if a.eta: P.update(json.load(open(a.eta))['params']); eta_src = a.eta
    tr, val, test = split_sections(a.mode)
    noise = not a.no_noise and not a.ict; cons = noise and not a.no_cons
    ex, kinds = build_examples(tr, hard=not a.no_hard and not a.ict, noise=noise, ict=a.ict, P=P, seed=a.seed)
    print(f'oʻqitish boʻlimlari {len(tr)}, tekshiruv {len(val)}, test {len(test)} | misollar {len(ex)}, qiyin manfiy bilan {sum(e["neg"] is not None for e in ex)} | η turlari {kinds}')
    if a.plain: tag = f"ft_{a.base.split('/')[-1]}"
    elif a.ict: tag = f"ict_{a.base.split('/')[-1]}"
    else: tag = f"snca_{a.base.split('/')[-1]}" + ('-nohard' if a.no_hard else '') + ('-nonoise' if a.no_noise else '') + ('-nocons' if a.no_cons and not a.no_noise else '')
    tag += ('-strict' if a.mode == 'strict' else '') + (f'-s{a.seed}' if a.seed else '')
    if a.tiny_test:
        tag = 'TINY-' + tag; OUTF = 'results_dense_FAKE.json'; m = tiny_model(); qp, dp = '', ''; ex = ex[:256]; a.epochs = 1
    else:
        from sentence_transformers import SentenceTransformer
        OUTF = 'results_dense.json'; qp, dp = MODELS.get(a.base, ('query: ', 'passage: '))
        m = SentenceTransformer(a.base); m.max_seq_length = 256
    dense_all.OUTF = OUTF
    R = json.load(open(OUTF)) if os.path.exists(OUTF) else {}
    hist, best = train(m, ex, qp, dp, a.epochs, a.gamma, cons, val, tag, seed=a.seed)
    R.setdefault('_finetune_info', {})[tag] = {'base': a.base, 'examples': len(ex), 'train_sections': len(tr), 'val_sections': len(val),
        'hard_negatives': not a.no_hard and not a.ict, 'noise': noise, 'consistency': cons, 'gamma': a.gamma if cons else 0, 'ict': a.ict,
        'eta': P if noise else None, 'eta_source': eta_src if noise else None, 'eta_kinds': kinds, 'tau': 0.05, 'batch': 32, 'lr': 2e-5,
        'epochs_max': a.epochs, 'best_epoch': best[1], 'history': hist, 'seed': a.seed, 'mode': a.mode}
    if a.tiny_test:
        class E:
            def __init__(s, m): s.m = m
            def enc(s, texts, query): return s.m.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
        enc = E(m)
    else:
        enc = STEncoder(a.base, tag)
    run_model(enc, tag, R, splits=('grouped',) if a.mode == 'strict' else ('random', 'grouped')); eval_noise(enc, tag, R, split='grouped' if a.mode == 'strict' else 'random')
    json.dump(R, open(OUTF, 'w'), indent=1, ensure_ascii=False); print('saqlandi:', OUTF, tag)
