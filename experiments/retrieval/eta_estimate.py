# -*- coding: utf-8 -*-
"""Oʻzbekcha kiritish xatolari modeli η parametrlarini haqiqiy soʻrovlardan baholash.

Kirish: har qatorda bitta foydalanuvchi soʻrovi boʻlgan matn fayli (masalan, BuxDU qidiruv jurnali yoki
foydalanuvchilardan yigʻilgan soʻrovlar) va lugʻat manbai (standart: sections_v.json dagi indekslangan matnlar).
Soʻz lugʻatda boʻlmasa, xato turi quyidagicha aniqlanadi (φ kanonik shaklda solishtiriladi):
  apos  — lotin soʻz, oʻ/gʻ ga apostrof qoʻshilganda lugʻat soʻzi chiqadi (masalan, togri → toʻgʻri);
  rukb  — kirill soʻz, у/к/г/х ning bir qismini ў/қ/ғ/ҳ ga almashtirganda lugʻat soʻzi chiqadi (кул → қўл);
  typo  — 4 harfdan uzun soʻz lugʻat soʻzidan bitta tahrir (oʻchirish, almashtirish, qoʻshish, qoʻshni harflar oʻrni) masofasida.
Lugʻatda yoʻq, lekin hech qaysi turga kirmagan soʻzlar «nomaʼlum» deb sanaladi (yangi atama, xorijiy soʻz).
Natija (JSON): soʻrov va soʻz darajasidagi sonlar hamda finetune2.py --eta uchun 'params'.
Ishga tushirish: python eta_estimate.py soʻrovlar.txt [--vocab-json sections_v.json] [--vocab-txt qoʻshimcha.txt] [--out eta_params.json]"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import re, json, argparse, itertools, collections
import uznorm
from dense_all import canon

CYR = re.compile(r'[А-Яа-яЁёЎўҚқҒғҲҳ]'); LAT = re.compile(r'[A-Za-z]')
WORD = re.compile(r"[^\W\d_]+(?:[ʻʼ'‘’`][^\W\d_]+)*", re.U)
RU2UZ = {'у': 'ў', 'к': 'қ', 'г': 'ғ', 'х': 'ҳ', 'У': 'Ў', 'К': 'Қ', 'Г': 'Ғ', 'Х': 'Ҳ'}

def key(w): return canon(w).lower()

def build_vocab(json_path, txt_paths):
    V = collections.Counter()
    if json_path:
        for s in json.load(open(json_path, encoding='utf-8')):
            for sc, t in s['v'].items():
                for w in WORD.findall(t): V[key(w)] += 1
    for p in txt_paths or []:
        for w in WORD.findall(open(p, encoding='utf-8').read()): V[key(w)] += 1
    return {w for w, c in V.items() if c >= 2 and len(w) > 1}

def deletes(w): return {w[:i] + w[i + 1:] for i in range(len(w))}

class Typo:
    """Bitta tahrir masofasini tez tekshirish (symmetric delete)."""
    def __init__(self, V):
        self.V = V; self.D = collections.defaultdict(set)
        for w in V:
            if len(w) > 3:
                for d in deletes(w): self.D[d].add(w)
    def near(self, w):
        if w in self.D: return True                                  # bitta harf tushib qolgan
        for d in deletes(w):
            if d in self.V or d in self.D: return True                # ortiqcha harf yoki almashtirish
        for i in range(len(w) - 1):                                   # qoʻshni harflar oʻrni almashgan
            if w[:i] + w[i + 1] + w[i] + w[i + 2:] in self.V: return True
        return False

def apos_fix(w, V):
    lw = w.lower(); pos = [i for i, c in enumerate(lw) if c in 'og' and (i + 1 == len(lw) or lw[i + 1] not in "ʻʼ'‘’`")]
    for n in range(1, min(3, len(pos)) + 1):
        for comb in itertools.combinations(pos, n):
            t = ''.join(c + ('ʻ' if i in comb else '') for i, c in enumerate(lw))
            if key(t) in V: return True
    return False

def rukb_fix(w, V):
    pos = [i for i, c in enumerate(w) if c in RU2UZ]
    for n in range(1, min(3, len(pos)) + 1):
        for comb in itertools.combinations(pos, n):
            t = ''.join(RU2UZ[c] if i in comb else c for i, c in enumerate(w))
            if key(t) in V: return True
    return False

def classify(q, V, T):
    words = WORD.findall(q); cyr = len(CYR.findall(q)) > len(LAT.findall(q)); out = []
    for w in words:
        k = key(w)
        if len(k) < 2 or k in V: out.append('ok'); continue
        if cyr and rukb_fix(w, V): out.append('rukb')
        elif not cyr and apos_fix(w, V): out.append('apos')
        elif len(k) > 4 and T.near(k): out.append('typo')
        else: out.append('unknown')
    return ('Kir' if cyr else 'Lat'), out

def estimate(queries, V):
    T = Typo(V); Qc = collections.Counter(); Wc = collections.Counter(); scripts = collections.Counter(); typo_words = typo_total = 0
    for q in queries:
        sc, lab = classify(q, V, T); scripts[sc] += 1; Wc.update(lab)
        errs = [x for x in lab if x in ('apos', 'rukb', 'typo')]
        if not errs: Qc['clean'] += 1; continue
        k = collections.Counter(errs).most_common(1)[0][0]; Qc[k] += 1
        if k == 'typo': typo_words += lab.count('typo'); typo_total += len(lab)
    n = sum(Qc.values()); ne = n - Qc['clean']
    params = {'p_noise': round(ne / n, 4) if n else None,
              'apos': round(Qc['apos'] / ne, 4) if ne else None, 'rukb': round(Qc['rukb'] / ne, 4) if ne else None,
              'typo': round(Qc['typo'] / ne, 4) if ne else None, 'typo_rate': round(typo_words / typo_total, 4) if typo_total else None}
    return {'n_queries': n, 'scripts': dict(scripts), 'query_types': dict(Qc), 'word_labels': dict(Wc), 'vocab_size': len(V),
            'params': {k: v for k, v in params.items() if v is not None},
            'note': 'Soʻrov turi — undagi eng koʻp uchragan xato turi. «unknown» soʻzlar xato hisoblanmaydi.'}

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('queries'); ap.add_argument('--vocab-json', default='sections_v.json')
    ap.add_argument('--vocab-txt', nargs='*'); ap.add_argument('--out', default='eta_params.json'); a = ap.parse_args()
    qs = [l.strip() for l in open(a.queries, encoding='utf-8') if l.strip()]
    res = estimate(qs, build_vocab(a.vocab_json, a.vocab_txt))
    json.dump(res, open(a.out, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    print(json.dumps(res, indent=1, ensure_ascii=False))
