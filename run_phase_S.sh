#!/bin/bash
set -e
cd "$(dirname "$0")"

echo "============================================"
echo "  Phase S: Univariate Benchmark (16 runs)"
echo "  4 datasets × pred=96 × 4 variants"
echo "============================================"

python data/download.py

COUNT=0
TOTAL=16

for DS in ETTh1 ETTm1 Electricity Weather; do
    for ABL in full no_n1 no_n2 baseline; do
        COUNT=$((COUNT + 1))
        echo "Run $COUNT/$TOTAL: [S] $DS pred=96 $ABL"
        python run.py --dataset $DS --pred_len 96 --mode S --ablation $ABL
    done
done

python scripts/analyze_ablation.py
echo "Phase S Complete!"
