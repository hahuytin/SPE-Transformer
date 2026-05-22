#!/usr/bin/env python3
import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from exp.exp_main import Experiment


DATASETS = ["ETTh1", "ETTm1", "Electricity", "Weather"]

BATCH_SIZES = {
    "ETTh1": 64, "ETTm1": 64,
    "Electricity": 16, "Weather": 32,
}


def parse_args():
    p = argparse.ArgumentParser(description="SPE-Transformer")
    p.add_argument("--dataset", type=str, default="ETTh1",
                    choices=DATASETS)
    p.add_argument("--mode", type=str, default="M", choices=["S", "M"])
    p.add_argument("--arch_mode", type=str, default="spe", choices=["spe", "fair"])
    p.add_argument("--seq_len", type=int, default=96)
    p.add_argument("--pred_len", type=int, default=96)
    p.add_argument("--d_model", type=int, default=64)
    p.add_argument("--d_ff", type=int, default=128)
    p.add_argument("--n_layers", type=int, default=2)
    p.add_argument("--n_heads", type=int, default=4)
    p.add_argument("--n_filter_scales", type=int, default=4)
    p.add_argument("--n_freq_bands", type=int, default=3)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--weight_decay", type=float, default=1e-2)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--max_epochs", type=int, default=100)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--min_delta", type=float, default=1e-4)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--ablation", type=str, default="full",
                    choices=["full", "no_n1", "no_n2", "no_n3", "baseline"])
    p.add_argument("--report_params_only", action="store_true")
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()

    if args.batch_size is None:
        args.batch_size = BATCH_SIZES.get(args.dataset, 64)

    exp = Experiment(args)
    result = exp.run()
    if not args.report_params_only:
        print(f"\n  {result['variant']} -> MSE={result['test_mse']:.6f} MAE={result['test_mae']:.6f}")


if __name__ == "__main__":
    main()
