#!/usr/bin/env bash
# Neyron tajribalar: GPU bilan taxminan 3 soat (Colab T4), CPU da 15+ soat.
set -e
cd "$(dirname "$0")"
B=intfloat/multilingual-e5-small
echo "=== 1/6: kutubxonalar ==="
python -m pip install -r requirements.txt
echo "=== 2/6: muzlatilgan embedding modellari (ikkala boʻlinish) ==="
python dense_all.py
ETA=""
if [ -f sorovlar.txt ]; then
  echo "=== 3/6: η parametrlarini haqiqiy soʻrovlardan baholash ==="
  python eta_estimate.py sorovlar.txt --out eta_params.json; ETA="--eta eta_params.json"
else
  echo "=== 3/6: sorovlar.txt yoʻq, η taxminiy ehtimollar bilan ==="
fi
echo "=== 4/6: SNCA, ablatsiyalar va taqqoslash usullari, 3 ta urugʻ (transduktiv) ==="
for S in 0 1 2; do
  python finetune2.py --base $B --seed $S --plain
  python finetune2.py --base $B --seed $S --ict
  python finetune2.py --base $B --seed $S $ETA
  python finetune2.py --base $B --seed $S $ETA --no-hard
  python finetune2.py --base $B --seed $S --no-noise
  python finetune2.py --base $B --seed $S $ETA --no-cons
done
echo "=== 5/6: qatʼiy rejim — test maqolalari oʻqitishda koʻrilmaydi, 3 ta urugʻ ==="
for S in 0 1 2; do
  python finetune2.py --base $B --seed $S --mode strict $ETA
  python finetune2.py --base $B --seed $S --mode strict --plain
done
echo "=== 6/6: qayta tartiblash ==="
python rerank.py --enc intfloat/multilingual-e5-base --ce BAAI/bge-reranker-v2-m3 --k 30
echo "TAYYOR. results_dense.json faylini ilmiy rahbarga yuboring."
