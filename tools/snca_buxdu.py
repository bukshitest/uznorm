# -*- coding: utf-8 -*-
"""SNCA ni BuxDU kurs fayllarining oʻzida belgisiz oʻqitish (4-maqola, 3.6-boʻlim).
Musbat juft: (boʻlim sarlavhasi, oʻz matni); qiyin manfiy: shu faylning boshqa boʻlimi;
soʻrov tomoni oʻzbekcha xatolar modeli η bilan buziladi; moslik hadi buzilgan va toza sarlavhani yaqin tutadi.
η parametrlari: --eta eta_params.json (experiments/retrieval/eta_estimate.py bilan haqiqiy soʻrovlardan baholangan).
Baholash soʻrovlari η ni baholash uchun ishlatilsa, SNCA natijalari bilan birga buni maqolada koʻrsating.
Boʻlimlarning 10% i tekshiruv uchun ajratiladi, eng yaxshi davr saqlanadi.
Ishlatish: python tools/snca_buxdu.py HUJJATLAR_PAPKASI [--epochs 3] [--eta eta_params.json]  ->  snca_buxdu/"""
import os, sys, json, random, collections, argparse
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qidiruv_baholash import index_folder, canon_text
from snca_core import ETA_DEFAULT, corrupt, train

def val_fn_factory(secs, val):
    import numpy as np
    docs = [canon_text(s["text"]) for s in secs]; vl = sorted(val); qs = [canon_text(secs[i]["heading"]) for i in vl]
    def f(enc_fn):
        D = enc_fn(docs, False); Q = enc_fn(qs, True); rr = []
        for qv, i in zip(Q, vl):
            rank = int((D @ qv > D[i] @ qv).sum()); rr.append(1 / (rank + 1) if rank < 10 else 0.0)
        return 100 * float(np.mean(rr))
    return f

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("folder"); ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--base", default="intfloat/multilingual-e5-small"); ap.add_argument("--gamma", type=float, default=0.5)
    ap.add_argument("--eta"); ap.add_argument("--out", default="snca_buxdu"); a = ap.parse_args()
    P = dict(ETA_DEFAULT)
    if a.eta: P.update(json.load(open(a.eta, encoding="utf-8"))["params"])
    secs = index_folder(a.folder); r = random.Random(0)
    ok = [i for i, s in enumerate(secs) if s["heading"] != "(kirish)" and s["heading"].strip() and len(s["text"].split()) >= 10]
    r.shuffle(ok); nv = max(1, len(ok) // 10); val = set(ok[:nv]); tr = set(ok[nv:])
    by = collections.defaultdict(list)
    for i in tr: by[secs[i]["doc"]].append(i)
    ex = []; kinds = collections.Counter()
    for i in sorted(tr):
        s = secs[i]; q, k = corrupt(s["heading"], r, P); kinds[k] += 1
        sib = [j for j in by[s["doc"]] if j != i]
        ex.append({"q": canon_text(q), "qc": canon_text(s["heading"]), "pos": canon_text(s["text"]),
                   "neg": canon_text(secs[r.choice(sib)]["text"]) if sib else None})
    print(len(secs), "boʻlim |", len(tr), "oʻqitish,", len(val), "tekshiruv | η turlari", dict(kinds))
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(a.base); m.max_seq_length = 256
    qp, dp = ("query: ", "passage: ") if "e5" in a.base else ("", "")
    hist, best = train(m, ex, qp, dp, a.epochs, a.gamma, True, val_fn_factory(secs, val), a.out)
    json.dump({"eta": P, "eta_source": a.eta or "assumed", "eta_kinds": dict(kinds), "history": hist, "best_epoch": best[1],
               "train_sections": len(tr), "val_sections": len(val)}, open(os.path.join(a.out, "snca_info.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("Saqlandi:", a.out + "/")
