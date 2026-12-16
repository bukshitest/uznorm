import re,collections,sys
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); import uznorm as Z
lex=set()
for line in open('data/apertium-uzb/apertium-uzb.uzb.lexc',encoding='utf-8'):
    m=re.match(r"^\s*([^\s!:;%<>]+)(?::[^\s;]+)?\s+[A-Za-z0-9\-/]+\s*;",line)
    if m:
        w=m.group(1).lower()
        if re.fullmatch(r"[a-zʻʼ'‘’`]+",w):
            lex.add(Z.A(w))
print(len(lex))
import random; random.seed(0); print(random.sample(sorted(lex),25))
ap=collections.Counter(c for w in lex for c in w if not c.isalpha()); print(ap.most_common(10))
open('data/apertium_lex.txt','w',encoding='utf-8').write('\n'.join(sorted(lex)))
