# -*- coding: utf-8 -*-
"""4-maqola rasmlari (600 dpi): Fig.2 soʻrov uzunligi, Fig.3 yozuvlar juftligi (maqola boʻyicha klasterli 95% CI bilan), Fig.1 sxema."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import sys, json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from ir_exp3 import *
OUT = sys.argv[1] if len(sys.argv) > 1 else '.'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9})
TEST = SPL['QH'][1]
runs = {'raw': evaluate(lex('QH', True, 'raw', 1.0), 'QH')['MRR'], 'N′': evaluate(lex('QH', True, 'N′', 1.0), 'QH')['MRR'],
        'S*': evaluate(lex('QH', True, 'N′+char3-5', 0.7), 'QH')['MRR']}
cl = np.array([sec_art[min(q['rel'])] for q in QH])
def ci(v, c, n=2000):
    u = np.unique(c); idx = {k: np.where(c == k)[0] for k in u}; r = np.random.RandomState(1); m = []
    for _ in range(n): m.append(v[np.concatenate([idx[k] for k in r.choice(u, len(u))])].mean())
    return np.percentile(m, 2.5) * 100, np.percentile(m, 97.5) * 100
L = np.array([len(QH[i]['text']['L95'].split()) for i in range(len(QH))])
groups_len = [('2', L == 2), ('3', L == 3), ('4', L == 4), ('5+', L >= 5)]
same = np.array([q['script'] == art_script[S[min(q['rel'])]['article']] for q in QH])
groups_pair = [('same', same), ('diff', ~same)]
LAB = {'en': {'raw': 'BM25 raw', 'N′': 'BM25 + N′', 'S*': 'S*', 'len': 'Query length (words)', 'mrr': 'MRR (%)',
              'same': 'Same script', 'diff': 'Different script'},
       'uz': {'raw': 'BM25 xom', 'N′': 'BM25 + N′', 'S*': 'S*', 'len': 'Soʻrov uzunligi (soʻz)', 'mrr': 'MRR (%)',
              'same': 'Bir xil yozuv', 'diff': 'Boshqa yozuv'}}
COL = {'raw': '#bdbdbd', 'N′': '#6baed6', 'S*': '#08519c'}
data = {}
def bars(groups, fname, lang, xlabel_key=None):
    fig, ax = plt.subplots(figsize=(5.2, 3.0)); w = 0.26; x = np.arange(len(groups))
    for k, sysn in enumerate(['raw', 'N′', 'S*']):
        means, lo, hi = [], [], []
        for g, mask in groups:
            m = mask[TEST]; v = runs[sysn][TEST][m]; c = cl[TEST][m]; mu = 100 * v.mean(); a, b = ci(v, c)
            means.append(mu); lo.append(mu - a); hi.append(b - mu); data.setdefault(fname, {}).setdefault(g, {'n': int(m.sum())})[sysn] = [round(mu, 1), round(a, 1), round(b, 1)]
        bb = ax.bar(x + (k - 1) * w, means, w, yerr=[lo, hi], capsize=2, color=COL[sysn], edgecolor='black', linewidth=0.4, label=LAB[lang][sysn], error_kw={'linewidth': 0.6})
        for xi, mu in zip(x + (k - 1) * w, means): ax.text(xi, 2, f'{mu:.1f}', ha='center', va='bottom', fontsize=7, rotation=90, color='white' if sysn == 'S*' else 'black')
    names = [(LAB[lang].get(g, g)) + f'\n(n = {int(mask[TEST].sum())})' for g, mask in groups]
    ax.set_xticks(x); ax.set_xticklabels(names); ax.set_ylabel(LAB[lang]['mrr']); ax.set_ylim(0, 75)
    if xlabel_key: ax.set_xlabel(LAB[lang][xlabel_key])
    ax.legend(frameon=False, ncol=3, loc='upper left', fontsize=8); ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout(); fig.savefig(f'{OUT}/{fname}_{lang}.png', dpi=600); plt.close(fig)

def pipeline(lang):
    T = {'en': dict(off='Offline (indexing and adaptation)', on='Online (query time)', files='Course files\n(DOCX, PDF)', seg='Section\nsegmentation', norm='Normalization\nN′ (lexical), φ (dense)',
                    bm='BM25 indexes\nsection + file\n(character 3–5-grams)', snca='SNCA adaptation\nheadings → own text,\nsibling negatives, η, ℒ_cons', enc='Section vectors\n(adapted encoder)',
                    q='Query\n(any script)', qn='N′(q), φ(q)', lex='s_lex: hierarchical\nBM25 (S*)', den='s_den: cosine', fus='Fusion\nCC or RRF', rr='Optional\ncross-encoder\nreranking', out='Ranked sections\n+ heading path\n(after access filter)'),
         'uz': dict(off='Oflayn (indekslash va moslashtirish)', on='Onlayn (soʻrov vaqti)', files='Kurs fayllari\n(DOCX, PDF)', seg='Boʻlimlarga\najratish', norm='Normallashtirish\nN′ (leksik), φ (dense)',
                    bm='BM25 indekslari\nboʻlim + fayl\n(belgi 3–5-grammlari)', snca='SNCA moslashtirish\nsarlavha → oʻz matni,\nqoʻshni manfiy, η, ℒ_cons', enc='Boʻlim vektorlari\n(moslashtirilgan enkoder)',
                    q='Soʻrov\n(istalgan yozuv)', qn='N′(q), φ(q)', lex='s_lex: ierarxik\nBM25 (S*)', den='s_den: kosinus', fus='Birlashtirish\nCC yoki RRF', rr='Ixtiyoriy\ncross-encoder\nqayta tartiblash', out='Tartiblangan boʻlimlar\n+ sarlavha yoʻli\n(ruxsat filtridan keyin)')}[lang]
    fig, ax = plt.subplots(figsize=(7.2, 3.6)); ax.set_xlim(0, 100); ax.set_ylim(0, 50); ax.axis('off')
    for y0, h, t, c in [(26, 23, T['off'], '#f3f6fa'), (1, 23, T['on'], '#fbf7f0')]:
        ax.add_patch(FancyBboxPatch((0.5, y0), 99, h, boxstyle='round,pad=0.2,rounding_size=1', fc=c, ec='#999999', lw=0.6)); ax.text(1.5, y0 + h - 1.5, t, fontsize=8, fontweight='bold', va='top')
    def box(x, y, w, h, t, fc='white'):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.2,rounding_size=0.8', fc=fc, ec='black', lw=0.6)); ax.text(x + w / 2, y + h / 2, t, ha='center', va='center', fontsize=6.6)
        return (x, y, w, h)
    def arr(a, b, style='-|>'):
        ax.annotate('', xy=b, xytext=a, arrowprops=dict(arrowstyle=style, lw=0.7, color='black', shrinkA=0, shrinkB=0))
    f = box(2, 32, 12, 9, T['files']); s = box(18, 32, 12, 9, T['seg']); n = box(34, 32, 15, 9, T['norm'])
    b = box(54, 38.5, 22, 8.5, T['bm'], '#e8f0fb'); sn = box(54, 27.5, 22, 9, T['snca'], '#fdeede'); e = box(80, 28, 18, 8, T['enc'], '#fdeede')
    arr((14, 36.5), (18, 36.5)); arr((30, 36.5), (34, 36.5)); arr((49, 38), (54, 42.5)); arr((49, 35), (54, 32)); arr((76, 32), (80, 32))
    q = box(2, 9, 11, 8, T['q']); qn = box(17, 9, 11, 8, T['qn']); lx = box(33, 13.5, 15, 7, T['lex'], '#e8f0fb'); dn = box(33, 3, 15, 7, T['den'], '#fdeede')
    fu = box(53, 8, 12, 8, T['fus']); rr = box(69, 8, 12, 8, T['rr']); o = box(85, 7, 13.5, 10, T['out'])
    arr((13, 13), (17, 13)); arr((28, 14), (33, 17)); arr((28, 12), (33, 6.5)); arr((48, 17), (53, 13)); arr((48, 6.5), (53, 11)); arr((65, 12), (69, 12)); arr((81, 12), (85, 12))
    fig.tight_layout(); fig.savefig(f'{OUT}/fig1_{lang}.png', dpi=600); plt.close(fig)

for lang in ['en', 'uz']:
    bars(groups_len, 'fig2', lang, 'len'); bars(groups_pair, 'fig3', lang); pipeline(lang)
json.dump(data, open('results_figs.json', 'w'), indent=1, ensure_ascii=False); print(json.dumps(data, ensure_ascii=False))
