#!/usr/bin/env python3
import os
import sys
import json
import glob

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import pandas as pd
from utils.plotting import plot_ablation_chart


def collect_results(results_dir="results"):
    rows = []
    for fpath in sorted(glob.glob(os.path.join(results_dir, "*.json"))):
        with open(fpath) as f:
            r = json.load(f)
        rows.append({
            "dataset": r["dataset"],
            "pred_len": r["pred_len"],
            "mode": r["mode"],
            "arch_mode": r.get("arch_mode", "spe"),
            "variant": r["variant"],
            "ablation": r.get("ablation", ""),
            "MSE": r["test_mse"],
            "MAE": r["test_mae"],
            "epochs": r.get("total_epochs", 0),
            "time_s": r.get("training_time_seconds", 0),
        })
    return pd.DataFrame(rows)


def print_table(df):
    print(f"\n{'='*80}")
    print("  RESULTS TABLE")
    print(f"{'='*80}")
    print(f"{'Dataset':<14} {'Pred':<6} {'Mode':<5} {'Arch':<6} {'Variant':<10} {'MSE':<10} {'MAE':<10} {'Epochs':<7} {'Time':<8}")
    print("-" * 80)
    for _, r in df.sort_values(["dataset", "pred_len", "mode", "arch_mode", "variant"]).iterrows():
        print(f"{r['dataset']:<14} {r['pred_len']:<6} {r['mode']:<5} {r['arch_mode']:<6} "
              f"{r['variant']:<10} {r['MSE']:<10.6f} {r['MAE']:<10.6f} "
              f"{r['epochs']:<7} {r['time_s']:<8.0f}")


def print_contribution(df):
    print(f"\n{'='*80}")
    print("  NOVELTY CONTRIBUTION ANALYSIS")
    print(f"{'='*80}")

    for label, abl_var, mode_filter in [
        ("N1 (Causal Filters)", "w/o N1", None),
        ("N2 (Multi-band Freq)", "w/o N2", None),
        ("N3 (Phase-Aware Attn)", "w/o N3", "M"),
    ]:
        improvements = []
        for (ds, pl, mode, arch_mode), grp in df.groupby(["dataset", "pred_len", "mode", "arch_mode"]):
            if mode_filter and mode != mode_filter:
                continue
            full = grp[grp["variant"] == "Full"]
            abl = grp[grp["variant"] == abl_var]
            if len(full) == 0 or len(abl) == 0:
                continue
            f_mse = full["MSE"].values[0]
            a_mse = abl["MSE"].values[0]
            if a_mse > 0:
                improvements.append((a_mse - f_mse) / a_mse * 100)

        if improvements:
            avg = sum(improvements) / len(improvements)
            pos = sum(1 for x in improvements if x > 0)
            total = len(improvements)
            tag = "POSITIVE" if avg > 0 else "NEGATIVE"
            print(f"  {label}: avg improvement = {avg:+.2f}% ({pos}/{total} positive) [{tag}]")
        else:
            print(f"  {label}: no data")


def main():
    results_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
    df = collect_results(results_dir)
    if df.empty:
        print("No results found.")
        return

    print_table(df)
    print_contribution(df)

    csv_path = os.path.join(results_dir, "benchmark_summary.csv")
    df.to_csv(csv_path, index=False)
    print(f"\n  Saved: {csv_path}")

    try:
        plot_ablation_chart(df, os.path.join(results_dir, "ablation_chart.png"))
        print(f"  Saved: results/ablation_chart.png")
    except Exception as e:
        print(f"  Chart failed: {e}")


if __name__ == "__main__":
    main()
