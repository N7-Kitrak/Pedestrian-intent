"""
plot_sfgru_sweep_results.py
============================
Same style/conventions as plot_sfgru_results.py, extended for the full
pose-backend x fusion-architecture sweep in sfgru_full_sweep_results.csv
(dataset, model, pose_backend, acc, auc, f1, precision, recall, n_seeds,
acc_std, auc_std, f1_std -- 3 seeds per row, 3 pose backends x 6 models
[SF-GRU + 5 attention variants] x 2 datasets = 36 rows).

Produces, per dataset (PIE, JAAD):
  - AUC by model, grouped by pose backend (none/openpose/rtmpose bars per model)
  - Accuracy by model, same grouping
  - A single-metric-per-model summary (best backend per model) for a quick read
"""

import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

MODEL_ORDER = [
    "SF-GRU",
    "pose_attention(box)",
    "pose_attention(pose)",
    "modality_fusion_attention",
    "cross_modal_attention",
    "other_modal_attention",
]
BACKEND_ORDER = ["none", "openpose", "rtmpose"]
BACKEND_COLORS = {"none": "tab:gray", "openpose": "tab:orange", "rtmpose": "tab:blue"}


def grouped_bar(ax, sub, metric, err_col, ylabel, title):
    """One bar-group per model, one bar per pose backend within the group,
    matching plot_sfgru_results.py's plain-bar style (no seaborn, no theming)."""
    models = [m for m in MODEL_ORDER if m in sub["model"].unique()]
    n_models = len(models)
    n_backends = len(BACKEND_ORDER)
    width = 0.8 / n_backends
    x = np.arange(n_models)

    for i, backend in enumerate(BACKEND_ORDER):
        vals, errs = [], []
        for m in models:
            row = sub[(sub["model"] == m) & (sub["pose_backend"] == backend)]
            if len(row) == 0:
                vals.append(np.nan)
                errs.append(0)
            else:
                vals.append(row[metric].values[0])
                errs.append(row[err_col].values[0])
        offset = (i - (n_backends - 1) / 2) * width
        ax.bar(x + offset, vals, width=width, yerr=errs, capsize=3,
               label=backend, color=BACKEND_COLORS[backend])

    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=30, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(title="Pose backend")
    ax.grid(True, axis="y")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="sfgru_full_sweep_results.csv", help="Path to sweep results CSV")
    args = parser.parse_args()

    df = pd.read_csv(args.csv)

    print("Loaded:", args.csv)
    print(df)

    for dataset in df["dataset"].unique():
        sub = df[df["dataset"] == dataset]

        # --------------------------------------
        # AUC by model, grouped by pose backend
        # --------------------------------------
        fig, ax = plt.subplots(figsize=(11, 5.5))
        grouped_bar(ax, sub, "auc", "auc_std", "AUC", f"SF-GRU: AUC by Model x Pose Backend ({dataset})")
        plt.tight_layout()
        plt.savefig(f"auc_by_model_backend_{dataset.lower()}.png")
        plt.close()

        # --------------------------------------
        # Accuracy by model, grouped by pose backend
        # --------------------------------------
        fig, ax = plt.subplots(figsize=(11, 5.5))
        grouped_bar(ax, sub, "acc", "acc_std", "Accuracy", f"SF-GRU: Accuracy by Model x Pose Backend ({dataset})")
        plt.tight_layout()
        plt.savefig(f"acc_by_model_backend_{dataset.lower()}.png")
        plt.close()

        # --------------------------------------
        # F1 by model, grouped by pose backend
        # --------------------------------------
        fig, ax = plt.subplots(figsize=(11, 5.5))
        grouped_bar(ax, sub, "f1", "f1_std", "F1", f"SF-GRU: F1 by Model x Pose Backend ({dataset})")
        plt.tight_layout()
        plt.savefig(f"f1_by_model_backend_{dataset.lower()}.png")
        plt.close()

        print(f"\nSaved for {dataset}:")
        print(f"  auc_by_model_backend_{dataset.lower()}.png")
        print(f"  acc_by_model_backend_{dataset.lower()}.png")
        print(f"  f1_by_model_backend_{dataset.lower()}.png")

    # --------------------------------------
    # PIE vs JAAD side-by-side, best-backend-per-model (headline comparison)
    # --------------------------------------
    best = df.loc[df.groupby(["dataset", "model"])["acc"].idxmax()]
    models = [m for m in MODEL_ORDER if m in best["model"].unique()]
    fig, ax = plt.subplots(figsize=(11, 5.5))
    x = np.arange(len(models))
    width = 0.35
    for i, dataset in enumerate(["PIE", "JAAD"]):
        vals = [best[(best["dataset"] == dataset) & (best["model"] == m)]["acc"].values[0] for m in models]
        offset = (i - 0.5) * width
        ax.bar(x + offset, vals, width=width, label=dataset)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=30, ha="right")
    ax.set_ylabel("Accuracy (best pose backend per model)")
    ax.set_title("SF-GRU: PIE vs JAAD, Best Accuracy per Model")
    ax.legend(title="Dataset")
    ax.grid(True, axis="y")
    plt.tight_layout()
    plt.savefig("acc_pie_vs_jaad_best.png")
    plt.close()
    print("\nSaved: acc_pie_vs_jaad_best.png")


if __name__ == "__main__":
    main()
