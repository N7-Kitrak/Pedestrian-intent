#!/usr/bin/env python
"""
Training script for SF-GRU with Attention Mechanism on PIE Dataset - Set 03 ONLY
Uses ONLY Set 03 data with all features including images

This script trains the SF-GRU model with attention on bounding box concatenation
using ONLY Set 03 from the PIE dataset.
"""

import argparse
import os
import sys
from sf_gru import SFGRU
from pie_data import PIE


POSE_FILE_PATH = '/home/kartikagrawal/Spring26/mmml/SF-GRU/data/features/pie/poses/pose_set03_rtmpose.pkl'

def train_set03(model_path=None, test_only=False):
    """
    Train SF-GRU model with attention on Set 03 of PIE dataset (SET03 ONLY)
    """
    print("=" * 80)
    print("SF-GRU Training with Attention Mechanism - PIE Set 03 ONLY")
    print("=" * 80)
    
    # Set the path to the PIE dataset
    dataset_path = '/home/kartikagrawal/Spring26/mmml/Dataset'
    
    print(f"\n📁 Dataset path: {dataset_path}")
    print(f"📊 Training on: Set 03 ONLY (filtering all other sets)")
    print(f"✨ Model: SF-GRU with Attention on Bounding Box Concatenation")
    print(f"📸 Features: Including image-based context (local_box, local_context)")
    
    # Initialize the dataset
    print("\n⏳ Initializing PIE dataset...")
    try:
        imdb = PIE(data_path=dataset_path)
        print("✓ Dataset initialized successfully\n")
    except Exception as e:
        print(f"✗ Error initializing dataset: {e}")
        return
    
    # Data options
    data_opts = {
        'fstride': 1,
        'data_split_type': 'default',
        'seq_type': 'crossing',
        'min_track_size': 75
    }
    
    data_opts['data_split_type'] = 'random'
    data_opts['random_params'] = {'ratios': None, 'val_data': True, 'regen_data': True}
    
    print("📋 Data Options:")
    for key, value in data_opts.items():
        if key != 'random_params':
            print(f"  {key}: {value}")
    print(f"  Using random split (includes all sets, will filter to set03)")
    
    # Model options with ALL features including images
    model_opts = {
        'obs_input_type': ['local_box', 'local_context', 'pose', 'box', 'speed'],
        'enlarge_ratio': 1.5,
        'pred_target_type': ['crossing'],
        'obs_length': 15,
        'time_to_event': 60,
        'dataset': 'pie',
        'normalize_boxes': True,
        'pose_file': POSE_FILE_PATH
    }
    
    print("\n🧠 Model Options:")
    for key, value in model_opts.items():
        if key == 'obs_input_type':
            print(f"  {key}: {value}")
            print(f"    ⚠️  'box' feature detected → Attention enabled!")
        elif key == 'pose_file':
            print(f"  {key}: {value}  (using RTM pose file)")
        else:
            print(f"  {key}: {value}")
    
    # Initialize model
    print("\n🤖 Initializing SF-GRU model...")
    try:
        method_class = SFGRU(num_hidden_units=256, regularizer_val=0.0001)
        print("✓ Model initialized successfully")
    except Exception as e:
        print(f"✗ Error initializing model: {e}")
        return
    
    beh_seq_train = None
    if not test_only:
        # Generate training data
        print("\n📊 Generating training data...")
        try:
            beh_seq_train_all = imdb.generate_data_trajectory_sequence('train', **data_opts)
            print(f"✓ Training data generated (before filtering)")
            print(f"  Total sequences: {len(beh_seq_train_all['image'])}")
            
            # FILTER TO KEEP ONLY SET03
            print(f"\n🔍 Filtering to set03 only...")
            set03_indices = []
            for idx, seq_images in enumerate(beh_seq_train_all['image']):
                if len(seq_images) > 0 and 'set03' in seq_images[0]:
                    set03_indices.append(idx)
            
            print(f"  Found {len(set03_indices)} set03 sequences out of {len(beh_seq_train_all['image'])}")
            
            # Create filtered dataset with only set03
            beh_seq_train = {}
            for key in beh_seq_train_all.keys():
                if isinstance(beh_seq_train_all[key], list):
                    beh_seq_train[key] = [beh_seq_train_all[key][i] for i in set03_indices]
                else:
                    beh_seq_train[key] = beh_seq_train_all[key]
            
            print(f"✓ Filtered training data to set03 only")
            print(f"  Final training sequences: {len(beh_seq_train['image'])}")
        except Exception as e:
            print(f"✗ Error generating training data: {e}")
            return
    else:
        print("\n⏭ Skipping training data generation because test-only mode is active.")
    
    if not test_only:
        # Train the model
        print("\n🚀 Starting training...")
        print("=" * 80)
        try:
            saved_files_path = method_class.train(
                beh_seq_train,
                batch_size=32,
                epochs=50,
                lr=0.000005,
                model_opts=model_opts
            )
            print("✓ Training completed successfully!")
            print(f"  Model saved to: {saved_files_path}")
        except Exception as e:
            print(f"✗ Error during training: {e}")
            import traceback
            traceback.print_exc()
            return
    else:
        if not model_path:
            print("✗ test-only mode requires --model-path to point to a saved model folder")
            return
        saved_files_path = model_path
        if not os.path.exists(os.path.join(saved_files_path, 'model.h5')):
            print(f"✗ Could not find saved model at {saved_files_path}")
            return
        print(f"✓ Using saved model at: {saved_files_path}")
    
    # Generate test data
    print("\n📊 Generating test data...")
    try:
        beh_seq_test_all = imdb.generate_data_trajectory_sequence('test', **data_opts)
        print(f"✓ Test data generated (before filtering)")
        print(f"  Total sequences: {len(beh_seq_test_all['image'])}")
        
        # FILTER TO KEEP ONLY SET03
        print(f"\n🔍 Filtering to set03 only...")
        set03_indices = []
        for idx, seq_images in enumerate(beh_seq_test_all['image']):
            if len(seq_images) > 0 and 'set03' in seq_images[0]:
                set03_indices.append(idx)
        
        print(f"  Found {len(set03_indices)} set03 sequences out of {len(beh_seq_test_all['image'])}")
        
        # Create filtered dataset with only set03
        beh_seq_test = {}
        for key in beh_seq_test_all.keys():
            if isinstance(beh_seq_test_all[key], list):
                beh_seq_test[key] = [beh_seq_test_all[key][i] for i in set03_indices]
            else:
                beh_seq_test[key] = beh_seq_test_all[key]
        
        print(f"✓ Filtered test data to set03 only")
        print(f"  Final test sequences: {len(beh_seq_test['image'])}")
    except Exception as e:
        print(f"✗ Error generating test data: {e}")
        return
    
    # Test the model
    print("\n🧪 Starting testing...")
    print("=" * 80)
    try:
        acc, auc, f1, precision, recall = method_class.test(
            beh_seq_test,
            model_path=saved_files_path
        )
        print("✓ Testing completed successfully!")
        print(f"\n📊 Test Results:")
        print(f"  Accuracy:  {acc:.4f}")
        print(f"  AUC:       {auc:.4f}")
        print(f"  F1:        {f1:.4f}")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall:    {recall:.4f}")
    except Exception as e:
        print(f"✗ Error during testing: {e}")
        import traceback
        traceback.print_exc()
        return
    
    print("=" * 80)
    print("✅ Training and testing completed successfully!")


def parse_args():
    parser = argparse.ArgumentParser(
        description='Train or test SF-GRU on PIE Set03 only with attention.'
    )
    parser.add_argument('--test-only', action='store_true', help='Only run testing on a saved model.')
    parser.add_argument('--model-path', type=str, default='', help='Path to the saved model folder when using --test-only.')
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    if args.test_only:
        train_set03(model_path=args.model_path, test_only=True)
    else:
        train_set03()
