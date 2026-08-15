# Run Instructions (Set03 Experiments)

This repository follows the normal SF-GRU setup pattern, with additional scripts for PIE `set03` experiments.

## 1) Setup environment

From repo root:

```bash
cd /home/kartikagrawal/Spring26/mmml/Pedestrian-intent
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install tensorflow keras scikit-learn numpy pillow h5py
```

If you already have a working SF-GRU Python environment, reuse it.

## 2) Dataset path

The Set03 scripts currently expect PIE data at:

- `/home/kartikagrawal/Spring26/mmml/Dataset`

If your dataset is elsewhere, update `dataset_path` in the training scripts.

## 3) Pose file note

The large pose file is intentionally excluded from Git:

- `data/features/pie/poses/pose_set03_rtmpose.pkl`

For pose-based experiments, place it at that path (or update `POSE_FILE_PATH` in script files).

## 4) Train/test Set03 (main)

```bash
cd /home/kartikagrawal/Spring26/mmml/Pedestrian-intent
python train_set03_only.py
```

Test-only on an existing model:

```bash
cd /home/kartikagrawal/Spring26/mmml/Pedestrian-intent
python train_set03_only.py --test-only --model-path /absolute/path/to/saved_model_folder
```

## 5) Variant scripts

```bash
python train_set03_vanila.py
python train_set03_pose_attention.py
python train_set03_modality_fusion_attention.py
python train_set03_cross_modal_attention.py
python train_set03_other_modal_attention.py
```

## 6) Evaluate latest model and generate visuals

```bash
cd /home/kartikagrawal/Spring26/mmml/Pedestrian-intent
python eval_latest_model.py
```

Optional explicit args:

```bash
python eval_latest_model.py \
  --dataset-path /home/kartikagrawal/Spring26/mmml/Dataset \
  --model-path /absolute/path/to/saved_model_folder \
  --variant auto \
  --set-id set03
```
