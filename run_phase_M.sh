#!/bin/bash
set -e
cd "$(dirname "$0")"

echo "============================================"
echo "  Phase M: Multivariate Benchmark (60 runs)"
echo "  4 datasets × 3 pred_lens × 5 variants"
echo "============================================"

python data/download.py

COUNT=0
TOTAL=60

for DS in ETTh1 ETTm1 Electricity Weather; do
    for PL in 96 336 720; do
        for ABL in full no_n1 no_n2 no_n3 baseline; do
            COUNT=$((COUNT + 1))
            echo "Run $COUNT/$TOTAL: [M] $DS pred=$PL $ABL"
            python run.py --dataset $DS --pred_len $PL --mode M --ablation $ABL
        done
    done
done

python scripts/analyze_ablation.py
echo "Phase M Complete!"
