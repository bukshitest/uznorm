# -*- coding: utf-8 -*-
"""SNCA oʻqitish yadrosi (maʼlumotlar toʻplamiga bogʻliq emas): η xatolar modeli va ℒ = ℒ_SNCA + γ·ℒ_cons oʻqitish sikli.
finetune2.py (D-JS) va tools/snca_buxdu.py (universitet fayllari) shu moduldan foydalanadi."""
import re, math, random
APO = re.compile(r"[ʻʼ'‘’`]"); ALPH = 'abdefghijklmnopqrstuvxyz'
RUKB = str.maketrans({'ў': 'у', 'Ў': 'У', 'қ': 'к', 'Қ': 'К', 'ғ': 'г', 'Ғ': 'Г', 'ҳ': 'х', 'Ҳ': 'Х'})
CYR = re.compile(r'[А-Яа-яЎўҚқҒғҲҳ]')
ETA_DEFAULT = {'p_noise': 0.5, 'apos': 1 / 3, 'rukb': 1 / 3, 'typo': 1 / 3, 'typo_rate': 0.2}

def typos(t, p, r):
    out = []
    for w in t.split(' '):
        if len(w) > 3 and w.isalpha() and r.random() < p:
            i = r.randrange(1, len(w) - 1); op = r.choice('dst')
            w = w[:i] + w[i + 1:] if op == 'd' else (w[:i] + r.choice(ALPH) + w[i + 1:] if op == 's' else w[:i - 1] + w[i] + w[i - 1] + w[i + 1:])
        out.append(w)
    return ' '.join(out)

def corrupt(h, r, P=ETA_DEFAULT, latin=None, cyr=None):
    """η: h — sarlavha; latin/cyr — uning lotin va kirill variantlari (boʻlsa). Qaytaradi (matn, tur).
    Mavjud boʻlmagan variant talab qiladigan tur ehtimoli qolgan turlarga taqsimlanadi."""
    if r.random() >= P['p_noise']: return h, 'clean'
    latin = latin if latin is not None else (None if CYR.search(h) else h)
    cyr = cyr if cyr is not None else (h if CYR.search(h) else None)
    kinds = [('apos', P['apos'], latin), ('rukb', P['rukb'], cyr), ('typo', P['typo'], h)]
    kinds = [(k, w, x) for k, w, x in kinds if x is not None and w > 0]
    k, _, x = r.choices(kinds, weights=[w for _, w, _ in kinds])[0]
    if k == 'apos': return APO.sub('', x), k
    if k == 'rukb': return x.translate(RUKB), k
    return typos(x, P['typo_rate'], r), k

def train(m, ex, qp, dp, epochs, gamma, use_cons, val_fn, save_path, bs=32, lr=2e-5, tau=0.05, seed=0, log=print):
    """ex: dict(q=buzilgan soʻrov, qc=toza soʻrov, pos=musbat matn, neg=qiyin manfiy yoki None), matnlar φ dan oʻtgan.
    val_fn(enc_fn) -> tekshiruv balli; eng yaxshi davr save_path ga saqlanadi. Qaytaradi (tarix, (eng yaxshi ball, davr))."""
    import torch, torch.nn.functional as F
    torch.manual_seed(seed); dev = m.device
    opt = torch.optim.AdamW(m.parameters(), lr=lr)
    per = math.ceil(len(ex) / bs); steps = epochs * per; warm = max(1, int(0.1 * steps))
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: (t + 1) / warm if t < warm else max(0.0, (steps - t) / max(1, steps - warm)))
    def emb(texts):
        f = (m.preprocess if hasattr(m, 'preprocess') else m.tokenize)(texts)
        f = {k: (v.to(dev) if hasattr(v, 'to') else v) for k, v in f.items()}
        return F.normalize(m(f)['sentence_embedding'], dim=-1)
    def enc_fn(texts, query):
        return m.encode([(qp if query else dp) + t for t in texts], batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    amp = dev.type == 'cuda'; scaler = torch.amp.GradScaler('cuda', enabled=amp)
    v = val_fn(enc_fn); hist = [{'epoch': 0, 'val': round(v, 2)}]; best = (-1.0, 0); log(f'davr 0, tekshiruv = {v:.2f}')
    r = random.Random(seed)
    for ep in range(1, epochs + 1):
        m.train(); r.shuffle(ex); tot = 0.0
        for b in range(0, len(ex), bs):
            B = ex[b:b + bs]
            if len(B) < 2: continue
            with torch.autocast('cuda', enabled=amp):
                Q = emb([qp + e['q'] for e in B])
                C = emb([dp + e['pos'] for e in B] + [dp + e['neg'] for e in B if e['neg']])
                lab = torch.arange(len(B), device=dev)
                loss = F.cross_entropy((Q @ C.T).float() / tau, lab)
                if use_cons:
                    Qc = emb([qp + e['qc'] for e in B])
                    loss = loss + gamma * F.cross_entropy((Q @ Qc.T).float() / tau, lab)
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sch.step(); tot += loss.item()
        m.eval(); v = val_fn(enc_fn)
        hist.append({'epoch': ep, 'loss': round(tot / per, 4), 'val': round(v, 2)}); log(f'davr {ep}, yoʻqotish {hist[-1]["loss"]}, tekshiruv = {v:.2f}')
        if v > best[0]: best = (v, ep); m.save(save_path)
    return hist, best
