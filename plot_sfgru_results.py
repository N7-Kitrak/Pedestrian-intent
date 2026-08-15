import argparse
import pandas as pd
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True, help="Path to experiment CSV")
    args = parser.parse_args()

    df = pd.read_csv(args.csv)

    print("Loaded:", args.csv)
    print(df)

    # --------------------------------------
    # AUC vs Time-to-Event
    # --------------------------------------
    plt.figure()
    for drop in df["drop"].unique():
        sub = df[df["drop"] == drop].sort_values("time_to_event")
        plt.plot(sub["time_to_event"], sub["auc"], marker="o", label=f"drop={drop}")

    plt.xlabel("Time to Event (frames)")
    plt.ylabel("AUC")
    plt.title("SF-GRU: AUC vs Time-to-Event")
    plt.legend()
    plt.grid(True)
    plt.savefig("auc_vs_tte.png")
    plt.close()

    # --------------------------------------
    # F1 vs Time-to-Event
    # --------------------------------------
    plt.figure()
    for drop in df["drop"].unique():
        sub = df[df["drop"] == drop].sort_values("time_to_event")
        plt.plot(sub["time_to_event"], sub["f1"], marker="o", label=f"drop={drop}")

    plt.xlabel("Time to Event (frames)")
    plt.ylabel("F1 Score")
    plt.title("SF-GRU: F1 vs Time-to-Event")
    plt.legend()
    plt.grid(True)
    plt.savefig("f1_vs_tte.png")
    plt.close()

    # --------------------------------------
    # Bar chart comparison at largest TTE
    # --------------------------------------
    if len(df["drop"].unique()) > 1:
        plt.figure()
        max_tte = df["time_to_event"].max()
        sub = df[df["time_to_event"] == max_tte]

        plt.bar(sub["drop"], sub["auc"])
        plt.xlabel("Dropped Modality")
        plt.ylabel("AUC")
        plt.title(f"AUC Comparison at TTE={max_tte}")
        plt.savefig("modality_drop_auc.png")
        plt.close()

    print("\nSaved:")
    print("  auc_vs_tte.png")
    print("  f1_vs_tte.png")
    if len(df["drop"].unique()) > 1:
        print("  modality_drop_auc.png")


if __name__ == "__main__":
    main()