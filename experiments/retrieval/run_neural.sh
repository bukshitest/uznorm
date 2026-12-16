#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
echo "=== 1/7: kutubxonalarni oʻrnatish ==="
python -m pip install -r requirements.txt
echo "=== 2/7: 6 ta embedding modeli (bir necha soat olishi mumkin) ==="
python dense_all.py
echo "=== 3/7: oddiy sarlavha–matn moslashtirish ==="
python finetune.py --base intfloat/multilingual-e5-small --epochs 2
ETA=""
if [ -f sorovlar.txt ]; then
  echo "=== 4/7: η parametrlarini haqiqiy soʻrovlardan baholash ==="
  python eta_estimate.py sorovlar.txt --out eta_params.json; ETA="--eta eta_params.json"
else
  echo "=== 4/7: sorovlar.txt yoʻq, η taxminiy ehtimollar bilan ishlatiladi ==="
fi
echo "=== 5/7: SNCA (toʻliq) ==="
python finetune2.py --base intfloat/multilingual-e5-small $ETA
echo "=== 6/7: SNCA ablatsiyalari va ICT ==="
python finetune2.py --base intfloat/multilingual-e5-small $ETA --no-hard
python finetune2.py --base intfloat/multilingual-e5-small --no-noise
python finetune2.py --base intfloat/multilingual-e5-small $ETA --no-cons
python finetune2.py --base intfloat/multilingual-e5-small --ict
echo "=== 7/7: qayta tartiblash ==="
python rerank.py --enc intfloat/multilingual-e5-base --ce BAAI/bge-reranker-v2-m3 --k 30
echo "TAYYOR. results_dense.json faylini ilmiy rahbarga yuboring."
