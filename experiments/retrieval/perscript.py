import json, numpy as np
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from ir_exp3 import *
TEST = SPL['QT'][1]
raw = evaluate(lex('QT', True, 'raw', 1.0), 'QT')['MRR']; nn = evaluate(lex('QT', True, 'N′', 1.0), 'QT')['MRR']
R = json.load(open('results_analysis.json')); R['QT_mixed_by_query_script'] = {}
for sc in ['L95', 'Kir', 'L26']:
    idx = [i for i in TEST if QT[i]['script'] == sc]
    R['QT_mixed_by_query_script'][sc] = {'n': len(idx), 'raw': round(100 * raw[idx].mean(), 1), 'N′': round(100 * nn[idx].mean(), 1), 'p': round(perm(nn[idx], raw[idx]), 4)}
print(R['QT_mixed_by_query_script']); json.dump(R, open('results_analysis.json', 'w'), indent=1, ensure_ascii=False)
