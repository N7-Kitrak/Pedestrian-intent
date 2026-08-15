import os
import csv
import argparse
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from tensorflow.keras.models import load_model
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score, precision_score, recall_score

from sf_gru import SFGRU
from pie_data import PIE


def load_model_opts(model_path):
    with open(os.path.join(model_path, "model_opts.pkl"), "rb") as f:
        try:
            return pickle.load(f)
        except Exception:
            return pickle.load(f, encoding="bytes")



def filter_by_min_len(test_raw, min_len):
    """
    Keep samples where image/bbox/center (and speed if present) are all long enough.
    """
    keep = []
    n = len(test_raw["image"])
    for i in range(n):
        ok = True

        # Core fields used by get_data_sequence slicing
        if len(test_raw["image"][i]) < min_len: ok = False
        if len(test_raw["bbox"][i]) < min_len: ok = False
        if len(test_raw["center"][i]) < min_len: ok = False

        # speed is used too (if present)
        if "obd_speed" in test_raw and len(test_raw["obd_speed"][i]) < min_len:
            ok = False

        # activities length check (label stream)
        if "activities" in test_raw and len(test_raw["activities"][i]) < min_len:
            ok = False

        if ok:
            keep.append(i)

    out = {}
    for k, v in test_raw.items():
        if isinstance(v, list):
            out[k] = [v[i] for i in keep]
        else:
            out[k] = v
    return out, keep, len(keep), n


def eval_once(method, test_data_raw, model_path, model_opts, drop=None):
    """
    drop: None | "speed" | "box" | "pose" | "local_box" | "local_context"
          Zeros that input at test time (keeps same input shapes).
    """
    try:
        model = load_model(os.path.join(model_path, "model.h5"))
    except ValueError as e:
        if "lr" in str(e):
            # Handle old model with lr parameter
            model = load_model(os.path.join(model_path, "model.h5"), compile=False)
            from tensorflow.keras.optimizers import Adam
            model.compile(loss='binary_crossentropy', optimizer=Adam(learning_rate=5e-6))
        else:
            raise
    # Minimum frames needed for slicing
    need = model_opts["obs_length"] + model_opts["time_to_event"]
    if model_opts.get("normalize_boxes", True):
        need += 1

    filtered_raw, _, kept, total = filter_by_min_len(test_data_raw, need)
    print(f"[filter] need>={need} kept={kept}/{total}")


    test_data, data_types, _ = method.get_data({"test": test_data_raw}, model_opts)
    X_list, y = test_data["test"][0], test_data["test"][1]

    if drop is not None:
        # map input names to index in X_list based on data_types order
        if drop not in data_types:
            raise ValueError(f"drop='{drop}' not in model input types {data_types}")
        idx = data_types.index(drop)
        X_list[idx] = np.zeros_like(X_list[idx])

    y_score = model.predict(X_list, batch_size=32, verbose=0).reshape(-1)
    y_true = y.reshape(-1)

    # Metrics
    auc = roc_auc_score(y_true, y_score)  # use scores, not rounded
    y_pred = (y_score >= 0.5).astype(int)
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)

    return {"acc": acc, "auc": auc, "f1": f1, "precision": prec, "recall": rec}


def eval_with_metadata(method, test_raw, model_path, model_opts, time_to_event):
    """
    Evaluate model and collect predictions with metadata for each sample
    """
    try:
        model = load_model(os.path.join(model_path, "model.h5"))
    except ValueError as e:
        if "lr" in str(e):
            # Handle old model with lr parameter
            model = load_model(os.path.join(model_path, "model.h5"), compile=False)
            from tensorflow.keras.optimizers import Adam
            model.compile(loss='binary_crossentropy', optimizer=Adam(learning_rate=5e-6))
        else:
            raise
    # Minimum frames needed for slicing
    need = model_opts["obs_length"] + time_to_event
    if model_opts.get("normalize_boxes", True):
        need += 1

    filtered_raw, kept_indices, kept, total = filter_by_min_len(test_raw, need)
    print(f"[filter] need>={need} kept={kept}/{total}")

    # Override time_to_event
    model_opts = dict(model_opts)
    model_opts["time_to_event"] = time_to_event

    test_data, data_types, _ = method.get_data({"test": filtered_raw}, model_opts)
    X_list, y = test_data["test"][0], test_data["test"][1]

    y_score = model.predict(X_list, batch_size=32, verbose=0).reshape(-1)
    y_true = y.reshape(-1)

    # Collect metadata for each sample
    sample_data = []
    for i in range(len(y_score)):
        # Get the original sample index
        orig_idx = kept_indices[i]
        
        # Calculate average speed
        speeds = [s[0] for s in filtered_raw["obd_speed"][orig_idx]]
        avg_speed = np.mean(speeds) if speeds else 0
        
        # Calculate box displacement (total movement of center)
        centers = filtered_raw["center"][orig_idx]
        if len(centers) > 1:
            start_center = np.array(centers[0])
            end_center = np.array(centers[-1])
            displacement = np.linalg.norm(end_center - start_center)
        else:
            displacement = 0
            
        sample_data.append({
            "prob": float(y_score[i]),
            "true_label": int(y_true[i]),
            "speed": avg_speed,
            "displacement": displacement,
            "time_to_event": time_to_event
        })
    
    return sample_data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pie_path", default=os.environ.get("PIE_PATH", ""), help="PIE dataset root")
    ap.add_argument("--model_path", default="data/models/pie/sf-rnn", help="pretrained model folder")
    ap.add_argument("--out_csv", default="sfgru_test_experiments.csv")
    ap.add_argument("--obs_length", type=int, default=15)
    ap.add_argument("--time_to_event_list", default="0,15,30,45,60")
    ap.add_argument("--drop_list", default="none,speed")
    args = ap.parse_args()

    if not args.pie_path:
        raise RuntimeError("Set PIE_PATH env var or pass --pie_path")

    # Build PIE test sequences (set03)
    imdb = PIE(data_path=args.pie_path)

    # Important: these should match your earlier run
    data_opts = {
        "fstride": 1,
        "subset": "default",
        "data_split_type": "default",
        "seq_type": "crossing",
        "min_track_size": 100,
    }
    test_raw = imdb.generate_data_trajectory_sequence("test", **data_opts)

    method = SFGRU()
    base_model_opts = load_model_opts(args.model_path)

    # We will override only obs_length / time_to_event, keep everything else as in pretrained opts
    base_model_opts = dict(base_model_opts)
    base_model_opts["obs_length"] = args.obs_length

    tte_list = [int(x) for x in args.time_to_event_list.split(",") if x.strip() != ""]
    drop_list = [x.strip() for x in args.drop_list.split(",") if x.strip() != ""]

    # Collect sample data for plotting
    all_sample_data = []
    for tte in tte_list:
        # Only use the base model (no drop) for the probability analysis
        sample_data = eval_with_metadata(method, test_raw, args.model_path, base_model_opts, tte)
        all_sample_data.extend(sample_data)
        print(f"Collected {len(sample_data)} samples for tte={tte}")

    # Convert to DataFrame
    df_samples = pd.DataFrame(all_sample_data)
    
    # Calculate median values for stratification
    speed_median = df_samples["speed"].median()
    displacement_median = df_samples["displacement"].median()
    
    # Add group labels
    df_samples["speed_group"] = df_samples["speed"].apply(lambda x: "high" if x >= speed_median else "low")
    df_samples["displacement_group"] = df_samples["displacement"].apply(lambda x: "high" if x >= displacement_median else "low")
    
    # Create the stratified plot
    import matplotlib.pyplot as plt
    
    plt.figure(figsize=(12, 8))
    
    # Group by speed and displacement
    groups = df_samples.groupby(["speed_group", "displacement_group"])
    
    colors = {"low_low": "blue", "low_high": "red", "high_low": "green", "high_high": "orange"}
    labels = {"low_low": "Low Speed, Low Disp", "low_high": "Low Speed, High Disp", 
              "high_low": "High Speed, Low Disp", "high_high": "High Speed, High Disp"}
    
    for (speed_g, disp_g), group in groups:
        group_key = f"{speed_g}_{disp_g}"
        
        # Separate positives and negatives
        pos = group[group["true_label"] == 1]
        neg = group[group["true_label"] == 0]
        
        # Plot positives
        if not pos.empty:
            pos_avg = pos.groupby("time_to_event")["prob"].mean()
            plt.plot(pos_avg.index, pos_avg.values, 
                    color=colors[group_key], linestyle="-", marker="o", 
                    label=f"{labels[group_key]} (crossing)")
        
        # Plot negatives  
        if not neg.empty:
            neg_avg = neg.groupby("time_to_event")["prob"].mean()
            plt.plot(neg_avg.index, neg_avg.values, 
                    color=colors[group_key], linestyle="--", marker="s",
                    label=f"{labels[group_key]} (not crossing)")
    
    plt.xlabel("Time to Event (frames)")
    plt.ylabel("Average Crossing Probability")
    plt.title("Crossing Probability vs Time, Stratified by Speed and Box Displacement")
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("probability_vs_time_stratified.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Speed median: {speed_median:.2f}")
    print(f"Displacement median: {displacement_median:.2f}")
    print("Saved plot: probability_vs_time_stratified.png")

    print("Done.")


if __name__ == "__main__":
    main()

