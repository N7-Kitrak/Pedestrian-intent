"""
plot_sfgru_sweep_results.py
============================
Same style/conventions as plot_sfgru_results.py, extended for the full
pose-backend x fusion-architecture sweep in sfgru_full_sweep_results.csv
(dataset, model, pose_backend, acc, auc, f1, precision, recall, n_seeds,
acc_std, auc_std, f1_std -- 3 seeds per row).

Produces, per dataset (PIE, JAAD):
  - a bar chart of AUC by model (with error bars across seeds)
  - a bar chart of accuracy by model
  - a grouped bar chart of acc/auc/f1 side by side per model
"""

import argparse
import pandas as pd
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="sfgru_full_sweep_results.csv", help="Path to sweep results CSV")
    args = parser.parse_args()

    df = pd.read_csv(args.csv)

    print("Loaded:", args.csv)
    print(df)

    for dataset in df["dataset"].unique():
        sub = df[df["dataset"] == dataset].copy()
        # order: vanilla SF-GRU (none/openpose/rtmpose) first, then attention variants
        sub["label"] = sub["model"] + " (" + sub["pose_backend"] + ")"

        # --------------------------------------
        # AUC by model
        # --------------------------------------
        plt.figure(figsize=(10, 5))
        plt.bar(sub["label"], sub["auc"], yerr=sub["auc_std"], capsize=4)
        plt.xlabel("Model")
        plt.ylabel("AUC")
        plt.title(f"SF-GRU: AUC by Model ({dataset})")
        plt.xticks(rotation=45, ha="right")
        plt.grid(True, axis="y")
        plt.tight_layout()
        plt.savefig(f"auc_by_model_{dataset.lower()}.png")
        plt.close()

        # --------------------------------------
        # Accuracy by model
        # --------------------------------------
        plt.figure(figsize=(10, 5))
        plt.bar(sub["label"], sub["acc"], yerr=sub["acc_std"], capsize=4, color="tab:orange")
        plt.xlabel("Model")
        plt.ylabel("Accuracy")
        plt.title(f"SF-GRU: Accuracy by Model ({dataset})")
        plt.xticks(rotation=45, ha="right")
        plt.grid(True, axis="y")
        plt.tight_layout()
        plt.savefig(f"acc_by_model_{dataset.lower()}.png")
        plt.close()

        # --------------------------------------
        # Grouped acc/auc/f1 comparison
        # --------------------------------------
        plt.figure(figsize=(12, 5))
        x = range(len(sub))
        width = 0.25
        plt.bar([i - width for i in x], sub["acc"], width=width, label="Accuracy")
        plt.bar([i for i in x], sub["auc"], width=width, label="AUC")
        plt.bar([i + width for i in x], sub["f1"], width=width, label="F1")
        plt.xticks(list(x), sub["label"], rotation=45, ha="right")
        plt.ylabel("Score")
        plt.title(f"SF-GRU: Acc / AUC / F1 by Model ({dataset})")
        plt.legend()
        plt.grid(True, axis="y")
        plt.tight_layout()
        plt.savefig(f"acc_auc_f1_by_model_{dataset.lower()}.png")
        plt.close()

        print(f"\nSaved for {dataset}:")
        print(f"  auc_by_model_{dataset.lower()}.png")
        print(f"  acc_by_model_{dataset.lower()}.png")
        print(f"  acc_auc_f1_by_model_{dataset.lower()}.png")


if __name__ == "__main__":
    main()
