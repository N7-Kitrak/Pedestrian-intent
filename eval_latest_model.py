#!/usr/bin/env python3
"""
Run inference with the latest saved SF-GRU model and save report-friendly outputs.

Outputs:
- predictions.csv
- summary.json
- annotated images grouped into tp/tn/fp/fn
"""

import argparse
import csv
import importlib
import json
import math
import os
from datetime import datetime

import h5py
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from pie_data import PIE
from utils import load_pickle_compat


REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
WORKSPACE_ROOT = os.path.dirname(REPO_ROOT)
DEFAULT_DATASET_PATH = os.path.join(WORKSPACE_ROOT, 'Dataset')
DEFAULT_POSE_PATH = os.path.join(REPO_ROOT, 'data', 'features', 'pie', 'poses', 'pose_set03_rtmpose.pkl')
MODEL_ROOTS = [
    os.path.join(WORKSPACE_ROOT, 'data', 'models', 'pie'),
    os.path.join(REPO_ROOT, 'data', 'models', 'pie'),
]


VARIANT_CLASS_MAP = {
    'box': ('sf_gru', 'SFGRU'),
    'vanilla': ('sf_gru_vanila', 'SFGRU'),
    'pose': ('sf_gru_pose_attention', 'SFGRU'),
    'fusion': ('sf_gru_modality_fusion_attention', 'SFGRUModalityFusion'),
    'cross_modal': ('sf_gru_cross_modal_attention', 'SFGRUCrossModalAttention'),
    'other_modal': ('sf_gru_other_modal_attention', 'SFGRUOtherModalAttention'),
}


def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate the latest SF-GRU model and save visualization outputs.')
    parser.add_argument('--dataset-path', default=DEFAULT_DATASET_PATH, help='Path to the PIE dataset root.')
    parser.add_argument('--model-path', default='', help='Optional path to a specific saved model folder.')
    parser.add_argument('--variant', default='auto', choices=['auto', 'box', 'vanilla', 'pose', 'fusion', 'cross_modal', 'other_modal'],
                        help='Model variant to use. Default: auto-detect from model.h5.')
    parser.add_argument('--set-id', default='set03', help='Set id to filter, e.g. set03.')
    parser.add_argument('--threshold', type=float, default=0.5, help='Classification threshold.')
    parser.add_argument('--max-samples', type=int, default=0, help='Optional max number of sequences to evaluate.')
    parser.add_argument('--max-visualizations', type=int, default=200, help='Max number of annotated images to save.')
    parser.add_argument('--output-dir', default='', help='Optional output directory. Defaults inside the model folder.')
    return parser.parse_args()


def list_model_dirs():
    model_dirs = []
    for root in MODEL_ROOTS:
        if not os.path.isdir(root):
            continue
        for child in os.listdir(root):
            model_dir = os.path.join(root, child)
            if os.path.isdir(model_dir) and os.path.isfile(os.path.join(model_dir, 'model.h5')):
                model_dirs.append(model_dir)
    return model_dirs


def find_latest_model_dir():
    model_dirs = list_model_dirs()
    if not model_dirs:
        raise FileNotFoundError('No saved model folders with model.h5 were found.')
    return max(model_dirs, key=os.path.getmtime)


def load_model_opts(model_dir):
    opts_path = os.path.join(model_dir, 'model_opts.pkl')
    with open(opts_path, 'rb') as file_obj:
        model_opts = load_pickle_compat(file_obj)
    return model_opts


def get_h5_layer_names(model_h5_path):
    with h5py.File(model_h5_path, 'r') as h5_file:
        if 'model_weights' in h5_file:
            return list(h5_file['model_weights'].keys())
        return list(h5_file.keys())


def detect_variant_from_h5(model_dir):
    layer_names = get_h5_layer_names(os.path.join(model_dir, 'model.h5'))
    joined = ' '.join(layer_names)
    if 'fusion_attention' in joined:
        return 'fusion'
    if 'cross_modal_attention' in joined:
        return 'cross_modal'
    if '_cross_attention' in joined or '_context_concat' in joined:
        return 'other_modal'
    if 'attention_pose' in joined:
        return 'pose'
    if 'attention_box' in joined:
        return 'box'
    return 'vanilla'


def resolve_variant(model_dir, model_opts, requested_variant):
    if requested_variant != 'auto':
        return requested_variant

    attention_on = model_opts.get('attention_on')
    if attention_on in {'pose', 'fusion', 'cross_modal', 'other_modal'}:
        return attention_on
    if attention_on == 'box':
        return 'box'

    return detect_variant_from_h5(model_dir)


def make_method_class(variant):
    module_name, class_name = VARIANT_CLASS_MAP[variant]
    module = importlib.import_module(module_name)
    cls = getattr(module, class_name)
    return cls(num_hidden_units=256, regularizer_val=0.0001)


def ensure_pose_file(model_opts, set_id):
    if 'pose' not in model_opts.get('obs_input_type', []):
        return model_opts
    pose_file = model_opts.get('pose_file')
    if pose_file and os.path.isabs(pose_file) and os.path.isfile(pose_file):
        return model_opts
    if set_id == 'set03' and os.path.isfile(DEFAULT_POSE_PATH):
        model_opts['pose_file'] = DEFAULT_POSE_PATH
    return model_opts


def filter_to_set(data_raw, set_id, max_samples=0):
    indices = []
    for index, seq_images in enumerate(data_raw['image']):
        if len(seq_images) > 0 and set_id in seq_images[0]:
            indices.append(index)
    if max_samples > 0:
        indices = indices[:max_samples]

    filtered = {}
    for key, value in data_raw.items():
        if isinstance(value, list):
            filtered[key] = [value[i] for i in indices]
        else:
            filtered[key] = value
    return filtered, indices


def build_model_for_inference(method_class, variant, data_types, data_sizes, model_opts, model_dir):
    if variant == 'fusion':
        model = method_class.stacked_rnn(data_types, data_sizes, attention_on='fusion')
    elif variant == 'cross_modal':
        model = method_class.stacked_rnn(data_types, data_sizes, attention_on='cross_modal')
    elif variant == 'other_modal':
        model = method_class.stacked_rnn(data_types, data_sizes, attention_on='other_modal')
    elif variant == 'pose':
        model = method_class.stacked_rnn(data_types, data_sizes, attention_on='pose')
    elif variant == 'box':
        model = method_class.stacked_rnn(data_types, data_sizes, attention_on=model_opts.get('attention_on', 'box'))
    else:
        model = method_class.stacked_rnn(data_types, data_sizes)
    model.load_weights(os.path.join(model_dir, 'model.h5'))
    return model


def extract_scalar(value, default=''):
    if isinstance(value, (list, tuple)) and value:
        return extract_scalar(value[0], default=default)
    if isinstance(value, np.ndarray):
        if value.size == 0:
            return default
        return extract_scalar(value.tolist(), default=default)
    return value if value != '' else default


def classify_case(pred_label, gt_label):
    if pred_label == 1 and gt_label == 1:
        return 'tp'
    if pred_label == 0 and gt_label == 0:
        return 'tn'
    if pred_label == 1 and gt_label == 0:
        return 'fp'
    return 'fn'


def compute_metrics(gt_labels, pred_scores, threshold):
    gt = np.asarray(gt_labels).astype(int)
    scores = np.asarray(pred_scores).astype(float)
    pred = (scores >= threshold).astype(int)
    accuracy = float(np.mean(pred == gt)) if len(gt) else 0.0
    tp = int(np.sum((pred == 1) & (gt == 1)))
    tn = int(np.sum((pred == 0) & (gt == 0)))
    fp = int(np.sum((pred == 1) & (gt == 0)))
    fn = int(np.sum((pred == 0) & (gt == 1)))
    precision = float(tp / (tp + fp)) if (tp + fp) else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) else 0.0
    f1 = float(2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'tp': tp,
        'tn': tn,
        'fp': fp,
        'fn': fn,
    }


def annotate_image(image_path, bbox, row_text, save_path):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    image = Image.open(image_path).convert('RGB')
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()

    if bbox is not None and len(bbox) >= 4:
        x1, y1, x2, y2 = [int(float(v)) for v in bbox[:4]]
        draw.rectangle([x1, y1, x2, y2], outline=(255, 0, 0), width=3)
        text_x = max(0, x1)
        text_y = max(0, y1 - 14)
    else:
        text_x, text_y = 5, 5

    draw.rectangle([text_x, text_y, text_x + 380, text_y + 40], fill=(0, 0, 0))
    draw.text((text_x + 5, text_y + 5), row_text, fill=(255, 255, 0), font=font)
    image.save(save_path)


def build_contact_sheet(rows, save_path, title, max_items=64, columns=4, thumb_size=(420, 260), padding=12):
    if not rows:
        return None

    selected_rows = rows[:max_items]
    font = ImageFont.load_default()
    cols = min(columns, len(selected_rows))
    rows_count = int(math.ceil(len(selected_rows) / float(cols)))
    title_height = 36
    sheet_width = cols * thumb_size[0] + (cols + 1) * padding
    sheet_height = title_height + rows_count * thumb_size[1] + (rows_count + 1) * padding
    sheet = Image.new('RGB', (sheet_width, sheet_height), color=(245, 245, 245))
    draw = ImageDraw.Draw(sheet)
    draw.text((padding, 8), title, fill=(0, 0, 0), font=font)

    for index, row in enumerate(selected_rows):
        image_path = row.get('annotated_image') or row.get('image_path')
        if not image_path or not os.path.isfile(image_path):
            continue
        tile = Image.open(image_path).convert('RGB')
        tile.thumbnail(thumb_size, Image.Resampling.LANCZOS if hasattr(Image, 'Resampling') else Image.LANCZOS)

        tile_canvas = Image.new('RGB', thumb_size, color=(255, 255, 255))
        paste_x = (thumb_size[0] - tile.size[0]) // 2
        paste_y = (thumb_size[1] - tile.size[1]) // 2
        tile_canvas.paste(tile, (paste_x, paste_y))

        x = padding + (index % cols) * (thumb_size[0] + padding)
        y = title_height + padding + (index // cols) * (thumb_size[1] + padding)
        sheet.paste(tile_canvas, (x, y))

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    sheet.save(save_path)
    return save_path


def build_combined_case_panel(case_to_path, save_path, title='Prediction Cases', panel_size=(900, 620), padding=24):
    available = [(case, path) for case, path in case_to_path.items() if path and os.path.isfile(path)]
    if not available:
        return None

    sheet_width = panel_size[0] * 2 + padding * 3
    sheet_height = panel_size[1] * 2 + padding * 3 + 32
    canvas = Image.new('RGB', (sheet_width, sheet_height), color=(245, 245, 245))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.text((padding, 8), title, fill=(0, 0, 0), font=font)

    layout = [('tp', 0, 0), ('tn', 1, 0), ('fp', 0, 1), ('fn', 1, 1)]
    for case, grid_x, grid_y in layout:
        path = case_to_path.get(case)
        if not path or not os.path.isfile(path):
            continue
        tile = Image.open(path).convert('RGB')
        tile.thumbnail(panel_size, Image.Resampling.LANCZOS if hasattr(Image, 'Resampling') else Image.LANCZOS)
        tile_canvas = Image.new('RGB', panel_size, color=(255, 255, 255))
        paste_x = (panel_size[0] - tile.size[0]) // 2
        paste_y = (panel_size[1] - tile.size[1]) // 2
        tile_canvas.paste(tile, (paste_x, paste_y))
        x = padding + grid_x * (panel_size[0] + padding)
        y = 32 + padding + grid_y * (panel_size[1] + padding)
        canvas.paste(tile_canvas, (x, y))
        draw.text((x + 8, y + 8), case.upper(), fill=(0, 0, 0), font=font)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    canvas.save(save_path)
    return save_path


def build_summary_bar_chart(metrics, save_path, title='Evaluation Summary', width=900, height=520, padding=60):
    chart = Image.new('RGB', (width, height), color=(255, 255, 255))
    draw = ImageDraw.Draw(chart)
    font = ImageFont.load_default()
    draw.text((padding, 16), title, fill=(0, 0, 0), font=font)

    plot_top = 60
    plot_bottom = height - 90
    plot_left = padding
    plot_right = width - padding
    plot_height = plot_bottom - plot_top
    plot_width = plot_right - plot_left
    draw.rectangle([plot_left, plot_top, plot_right, plot_bottom], outline=(0, 0, 0), width=2)

    metric_items = [
        ('Accuracy', metrics['accuracy']),
        ('Precision', metrics['precision']),
        ('Recall', metrics['recall']),
        ('F1', metrics['f1']),
    ]
    bar_width = max(40, plot_width // (len(metric_items) * 2))
    gap = bar_width
    colors = [(52, 152, 219), (46, 204, 113), (241, 196, 15), (231, 76, 60)]

    for idx, ((label, value), color) in enumerate(zip(metric_items, colors)):
        x1 = plot_left + gap // 2 + idx * (bar_width + gap)
        x2 = x1 + bar_width
        bar_height = int(value * plot_height)
        y1 = plot_bottom - bar_height
        draw.rectangle([x1, y1, x2, plot_bottom], fill=color, outline=(0, 0, 0))
        draw.text((x1, plot_bottom + 10), label, fill=(0, 0, 0), font=font)
        draw.text((x1, max(plot_top, y1 - 16)), '{:.3f}'.format(value), fill=(0, 0, 0), font=font)

    counts = [('TP', metrics['tp']), ('TN', metrics['tn']), ('FP', metrics['fp']), ('FN', metrics['fn'])]
    counts_text = '  '.join(['{}={}'.format(name, value) for name, value in counts])
    draw.text((padding, height - 28), counts_text, fill=(0, 0, 0), font=font)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    chart.save(save_path)
    return save_path


def main():
    args = parse_args()

    model_dir = os.path.abspath(args.model_path) if args.model_path else find_latest_model_dir()
    model_opts = load_model_opts(model_dir)
    model_opts = ensure_pose_file(model_opts, args.set_id)
    variant = resolve_variant(model_dir, model_opts, args.variant)
    if variant not in VARIANT_CLASS_MAP:
        raise ValueError('Unsupported variant: {}'.format(variant))

    method_class = make_method_class(variant)

    output_dir = args.output_dir or os.path.join(model_dir, 'report_eval_' + datetime.now().strftime('%Y%m%d_%H%M%S'))
    output_dir = os.path.abspath(output_dir)
    os.makedirs(output_dir, exist_ok=True)

    print('Using model folder: {}'.format(model_dir))
    print('Detected variant: {}'.format(variant))
    print('Output dir: {}'.format(output_dir))

    imdb = PIE(data_path=args.dataset_path)
    data_opts = {
        'fstride': 1,
        'data_split_type': 'random',
        'seq_type': 'crossing',
        'min_track_size': 75,
        'random_params': {'ratios': None, 'val_data': True, 'regen_data': True},
    }

    raw_test = imdb.generate_data_trajectory_sequence('test', **data_opts)
    filtered_test, kept_indices = filter_to_set(raw_test, args.set_id, max_samples=args.max_samples)
    print('Filtered {} sequences for {}'.format(len(filtered_test['image']), args.set_id))

    original_cwd = os.getcwd()
    os.chdir(WORKSPACE_ROOT)
    try:
        test_data, data_types, data_sizes = method_class.get_data({'test': filtered_test}, model_opts)
        processed_meta = method_class.get_data_sequence(
            filtered_test,
            model_opts['obs_length'],
            model_opts['time_to_event'],
            model_opts['normalize_boxes']
        )
    finally:
        os.chdir(original_cwd)

    model = build_model_for_inference(method_class, variant, data_types, data_sizes, model_opts, model_dir)
    predictions = model.predict(test_data['test'][0], batch_size=32, verbose=1).reshape(-1)

    gt_labels = [int(float(extract_scalar(label, default=0))) for label in processed_meta['acts']]
    metrics = compute_metrics(gt_labels, predictions, args.threshold)

    csv_path = os.path.join(output_dir, 'predictions.csv')
    image_root = os.path.join(output_dir, 'images')
    aggregate_root = os.path.join(output_dir, 'aggregates')
    summary_path = os.path.join(output_dir, 'summary.json')

    rows = []
    for index, score in enumerate(predictions):
        image_path = processed_meta['image'][index][-1]
        bbox = processed_meta['box_org'][index][-1] if 'box_org' in processed_meta else processed_meta['box'][index][-1]
        ped_id = extract_scalar(processed_meta['ped_id'][index][-1], default='unknown')
        gt_label = gt_labels[index]
        pred_label = int(score >= args.threshold)
        case_name = classify_case(pred_label, gt_label)
        set_id = image_path.split('/')[-3]
        video_id = image_path.split('/')[-2]
        speed = ''
        if 'speed' in processed_meta:
            speed = float(extract_scalar(processed_meta['speed'][index][-1], default=0.0))

        rows.append({
            'seq_index': index,
            'set_id': set_id,
            'video_id': video_id,
            'ped_id': ped_id,
            'image_path': image_path,
            'prediction_score': float(score),
            'prediction_label': pred_label,
            'ground_truth': gt_label,
            'case': case_name,
            'speed': speed,
            'bbox': [float(v) for v in bbox[:4]],
        })

    rows_sorted_for_vis = sorted(rows, key=lambda row: abs(row['prediction_score'] - args.threshold), reverse=True)
    for vis_index, row in enumerate(rows_sorted_for_vis[:args.max_visualizations]):
        image_name = '{:04d}_{}_{}_{}.jpg'.format(vis_index, row['case'], row['video_id'], row['ped_id'])
        save_path = os.path.join(image_root, row['case'], image_name)
        text = 'pred={:.3f} gt={} pid={}'.format(row['prediction_score'], row['ground_truth'], row['ped_id'])
        annotate_image(row['image_path'], row['bbox'], text, save_path)
        row['annotated_image'] = save_path

    aggregate_paths = {}
    rows_with_images = [row for row in rows if row.get('annotated_image')]
    correct_rows = [row for row in rows_with_images if row['case'] in ('tp', 'tn')]
    wrong_rows = [row for row in rows_with_images if row['case'] in ('fp', 'fn')]

    aggregate_specs = [
        ('correct', correct_rows, 'Correct Predictions'),
        ('wrong', wrong_rows, 'Wrong Predictions'),
        ('tp', [row for row in rows_with_images if row['case'] == 'tp'], 'True Positives'),
        ('tn', [row for row in rows_with_images if row['case'] == 'tn'], 'True Negatives'),
        ('fp', [row for row in rows_with_images if row['case'] == 'fp'], 'False Positives'),
        ('fn', [row for row in rows_with_images if row['case'] == 'fn'], 'False Negatives'),
    ]

    for key, grouped_rows, title in aggregate_specs:
        output_path = os.path.join(aggregate_root, key + '_contact_sheet.jpg')
        built_path = build_contact_sheet(
            grouped_rows,
            output_path,
            title=title,
            max_items=min(args.max_visualizations, 64),
            columns=4,
            thumb_size=(420, 260),
            padding=12,
        )
        if built_path:
            aggregate_paths[key] = built_path

    confidence_sorted = sorted(rows_with_images, key=lambda row: row['prediction_score'], reverse=True)
    top_confidence_correct = sorted(correct_rows, key=lambda row: abs(row['prediction_score'] - row['ground_truth']), reverse=True)
    top_confidence_wrong = sorted(wrong_rows, key=lambda row: abs(row['prediction_score'] - row['ground_truth']), reverse=True)

    extra_aggregate_specs = [
        ('top_confidence_correct', top_confidence_correct, 'Top-Confidence Correct Predictions'),
        ('top_confidence_wrong', top_confidence_wrong, 'Top-Confidence Wrong Predictions'),
        ('top_scores', confidence_sorted, 'Highest Prediction Scores'),
    ]

    for key, grouped_rows, title in extra_aggregate_specs:
        output_path = os.path.join(aggregate_root, key + '_contact_sheet.jpg')
        built_path = build_contact_sheet(
            grouped_rows,
            output_path,
            title=title,
            max_items=min(args.max_visualizations, 32),
            columns=4,
            thumb_size=(420, 260),
            padding=12,
        )
        if built_path:
            aggregate_paths[key] = built_path

    combined_panel_path = build_combined_case_panel(
        {case: aggregate_paths.get(case) for case in ('tp', 'tn', 'fp', 'fn')},
        os.path.join(aggregate_root, 'combined_cases_panel.jpg'),
        title='TP / TN / FP / FN Overview'
    )
    if combined_panel_path:
        aggregate_paths['combined_cases_panel'] = combined_panel_path

    summary_chart_path = build_summary_bar_chart(
        metrics,
        os.path.join(aggregate_root, 'summary_metrics_chart.jpg'),
        title='Evaluation Metrics Summary'
    )
    if summary_chart_path:
        aggregate_paths['summary_metrics_chart'] = summary_chart_path

    fieldnames = ['seq_index', 'set_id', 'video_id', 'ped_id', 'image_path', 'prediction_score',
                  'prediction_label', 'ground_truth', 'case', 'speed', 'bbox', 'annotated_image']
    with open(csv_path, 'w', newline='') as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            serializable = dict(row)
            serializable.setdefault('annotated_image', '')
            serializable['bbox'] = json.dumps(serializable['bbox'])
            writer.writerow(serializable)

    summary = {
        'model_dir': model_dir,
        'variant': variant,
        'dataset_path': args.dataset_path,
        'set_id': args.set_id,
        'threshold': args.threshold,
        'num_sequences': len(rows),
        'max_visualizations': min(args.max_visualizations, len(rows)),
        'metrics': metrics,
        'csv_path': csv_path,
        'image_dir': image_root,
        'aggregate_dir': aggregate_root,
        'aggregate_images': aggregate_paths,
        'model_opts': model_opts,
    }
    with open(summary_path, 'w') as json_file:
        json.dump(summary, json_file, indent=2)

    print('Saved predictions to {}'.format(csv_path))
    print('Saved summary to {}'.format(summary_path))
    print('Saved annotated images under {}'.format(image_root))
    if aggregate_paths:
        print('Saved aggregate contact sheets under {}'.format(aggregate_root))
    print('Metrics: accuracy={accuracy:.4f} precision={precision:.4f} recall={recall:.4f} f1={f1:.4f}'.format(**metrics))


if __name__ == '__main__':
    main()
