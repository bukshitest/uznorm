import sys,time,unicodedata,json,re
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); import uznorm as Z
from UzMorphAnalyser import UzMorphAnalyser
import UzbekStemmer.UzbekStemmer as US
uma=UzMorphAnalyser()
lat=open('data/udhr2/uzn_latn.txt',encoding='utf-8').read()
V=sorted(set(w.lower() for w in Z.TOKEN.findall(unicodedata.normalize('NFC',lat))))
def uzb(w):
    f=[n for n in dir(US) if n.lower() in ('stem','stemmer')]
    r=US.UzStemmer(w)
    return r[0] if isinstance(r,(tuple,list)) else r
cands={'UzMorphAnalyser':lambda w: uma.stem(w)}
def safe(f):
    def g(w):
        try: return f(w)
        except Exception: return w
    return g
cands['UzbekStemmer (ʻ kirish)']=safe(uzb)
OK='\u02bb'; TT='\u02bc'
cands['UzbekStemmer (\' kirish)']=safe(lambda w: uzb(w.replace(OK,"'").replace(TT,"'")).replace("'",OK))
cands['UzMorphAnalyser (\' kirish)']=lambda w: uma.stem(w.replace(OK,"'").replace(TT,"'")).replace("'",OK)
R={}
for name,f in cands.items():
    t0=time.perf_counter(); S=[f(w) for w in V]; dt=time.perf_counter()-t0
    S2=[f(s) for s in S]
    R[name]={'V':len(V),'stems':len(set(S)),'LR':round(100*(1-len(set(S))/len(V)),1),
             'idempotent':round(100*sum(a==b for a,b in zip(S,S2))/len(V),1),'w_per_s':int(len(V)/dt),
             'broken':sum(1 for x in S if not x or x[0] in "ʻʼ'"),'examples':[p for p in zip(V,S) if 'ʻ' in p[0]][:6]}
print(json.dumps(R,ensure_ascii=False,indent=1)); json.dump(R,open('results/stem_results.json','w',encoding='utf-8'),ensure_ascii=False,indent=1)

# Oʻzbek tilida qoʻshimchalar soʻz oxiriga qoʻshiladi: asos soʻzning boshlangʻich qismi boʻlishi kerak
def norm(x): return x.replace('‘',OK).replace("'",OK)
for name,f in cands.items():
    S=[norm(f(w)) for w in V]
    notpref=[(w,s) for w,s in zip(V,S) if not w.startswith(s)]
    R[name]['not_prefix']=len(notpref); R[name]['not_prefix_pct']=round(100*len(notpref)/len(V),1); R[name]['np_ex']=notpref[:8]
json.dump(R,open('results/stem_results.json','w',encoding='utf-8'),ensure_ascii=False,indent=1)
for k,v in R.items(): print(k, v['not_prefix'], v['not_prefix_pct'], v['np_ex'][:6])
