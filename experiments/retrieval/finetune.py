# -*- coding: utf-8 -*-
"""Enkoderni qoʻlda belgilangan maʼlumotsiz moslashtirish: oʻquv juftlari = (boʻlim sarlavhasi, boʻlim matni).
Faqat QH ning DEV qismidagi va QH ga kirmagan (takroriy/qisqa) sarlavhali boʻlimlar ishlatiladi; QH TEST boʻlimlari
sarlavhalari oʻqitishda ishlatilmaydi. Yozuvga invariantlikni oʻrgatish uchun har bir juft tasodifiy yozuvga oʻgiriladi.
Ishga tushirish: python finetune.py --base intfloat/multilingual-e5-small [--epochs 2] [--fake]"""
import os, json, random, argparse, numpy as np
from ir_exp3 import *
from dense_all import canon, MODELS, run_model, STEncoder, FakeEncoder

def train_pairs(seed=0):
    r = random.Random(seed); test_secs = {list(QH[i]['rel'])[0] for i in SPL['QH'][1]}
    pairs = []
    for i, s in enumerate(S):
        if i in test_secs: continue
        for sc in SCR:
            h, b = split(s['v'][sc])
            if len(h.split()) >= 1 and len(b.split()) >= 10 and r.random() < 0.5:
                pairs.append((canon(h), canon(b)))
    r.shuffle(pairs); return pairs

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--base', default='intfloat/multilingual-e5-small'); ap.add_argument('--epochs', type=int, default=2)
    ap.add_argument('--fake', action='store_true'); a = ap.parse_args()
    pairs = train_pairs(); print('oʻquv juftlari:', len(pairs), '(QH test boʻlimlari chiqarib tashlangan)')
    if a.fake:
        print('fake rejim: oʻqitish oʻtkazib yuborildi'); raise SystemExit
    from sentence_transformers import SentenceTransformer, InputExample, losses
    from torch.utils.data import DataLoader
    qp, dp = MODELS.get(a.base, ('query: ', 'passage: '))
    m = SentenceTransformer(a.base); m.max_seq_length = 256
    ex = [InputExample(texts=[qp + h, dp + b]) for h, b in pairs]
    dl = DataLoader(ex, shuffle=True, batch_size=16)
    loss = losses.MultipleNegativesRankingLoss(m)
    out = f"ft_{a.base.split('/')[-1]}"
    m.fit(train_objectives=[(dl, loss)], epochs=a.epochs, warmup_steps=int(0.1 * len(dl) * a.epochs), show_progress_bar=True)
    m.save(out)
    import dense_all; dense_all.OUTF = 'results_dense.json'
    R = json.load(open('results_dense.json')) if os.path.exists('results_dense.json') else {}
    R.setdefault('_finetune_info', {})[out] = {'base': a.base, 'pairs': len(pairs), 'epochs': a.epochs, 'batch': 16, 'loss': 'MultipleNegativesRanking'}
    run_model(STEncoder(a.base, out), out, R)
