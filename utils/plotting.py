import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_dynamics(result, save_path):
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    train_loss = result.get("train_loss_history", [])
    val_loss = result.get("val_loss_history", [])
    epochs = list(range(1, len(train_loss) + 1))

    axes[0, 0].plot(epochs, train_loss, label="Train")
    axes[0, 0].plot(epochs, val_loss, label="Val")
    axes[0, 0].set_title("Loss Curves")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("MSE")
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    n1_norms = result.get("n1_filter_norms_history", [])
    if n1_norms and len(n1_norms) > 0:
        n1_arr = np.array(n1_norms)
        for s in range(n1_arr.shape[1]):
            axes[0, 1].plot(epochs[:len(n1_arr)], n1_arr[:, s], label=f"Scale {s}")
        axes[0, 1].set_title("N1 Filter Norms")
        axes[0, 1].legend()
    else:
        axes[0, 1].set_title("N1 (disabled)")

    n2_band = result.get("n2_band_importance_history", [])
    if n2_band and len(n2_band) > 0:
        n2_arr = np.array(n2_band)
        for k in range(n2_arr.shape[1]):
            axes[1, 0].plot(epochs[:len(n2_arr)], n2_arr[:, k], label=f"Band {k}")
        axes[1, 0].set_title("N2 Band Importance")
        axes[1, 0].legend()
    else:
        axes[1, 0].set_title("N2 (disabled)")

    n3_gate = result.get("n3_gate_history", [])
    n3_alpha = result.get("n3_alpha_history", [])
    if n3_gate:
        axes[1, 1].plot(epochs[:len(n3_gate)], n3_gate, label="Gate")
        if n3_alpha:
            axes[1, 1].plot(epochs[:len(n3_alpha)], n3_alpha, label="Alpha")
        axes[1, 1].set_title("N3 Gate/Alpha")
        axes[1, 1].legend()
    else:
        axes[1, 1].set_title("N3 (disabled)")

    test_mse = result.get("test_mse", 0)
    test_mae = result.get("test_mae", 0)
    plt.suptitle(f"MSE={test_mse:.4f}  MAE={test_mae:.4f}", fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=100)
    plt.close()


def plot_ablation_chart(df, save_path):
    import pandas as pd
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

    groups = list(df.groupby(["dataset", "pred_len", "mode"]))
    n = len(groups)
    if n == 0:
        return

    ncols = min(4, n)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows), squeeze=False)

    for idx, ((ds, pl, mode), grp) in enumerate(groups):
        r, c = divmod(idx, ncols)
        ax = axes[r][c]
        variants = grp["variant"].tolist()
        mses = grp["MSE"].tolist()
        colors = ["#2ecc71" if v == "Full" else "#e74c3c" for v in variants]
        bars = ax.bar(variants, mses, color=colors, alpha=0.8)
        ax.set_title(f"{ds} | {pl} | {mode}", fontsize=10)
        ax.set_ylabel("MSE")
        for bar, val in zip(bars, mses):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    f"{val:.4f}", ha="center", va="bottom", fontsize=7)

    for idx in range(n, nrows * ncols):
        r, c = divmod(idx, ncols)
        axes[r][c].set_visible(False)

    plt.suptitle("Ablation: MSE by Variant", fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
