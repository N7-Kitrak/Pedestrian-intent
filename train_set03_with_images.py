#!/usr/bin/env python
"""
Training script for SF-GRU with Attention Mechanism on PIE Dataset - Set 03 ONLY
Uses all features including image-based features (local_box, local_context)

This trains on set03 which has images available.
"""

import os
import sys
from sf_gru import SFGRU
from pie_data import PIE

def train_set03_with_images():
    """
    Train SF-GRU model with attention on Set 03 of PIE dataset, using ALL features
    """
    print("=" * 80)
    print("SF-GRU Training with Attention Mechanism - PIE Set 03 (WITH IMAGES)")
    print("=" * 80)
    
    # Set the path to the PIE dataset
    dataset_path = '/home/kartikagrawal/Spring26/mmml/Dataset'
    
    print(f"\n📁 Dataset path: {dataset_path}")
    print(f"📊 Training on: Set 03 ONLY (has images)")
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
    
    # Data options - Set03 only (has images)
    data_opts = {
        'fstride': 1,
        'data_split_type': 'default',
        'seq_type': 'crossing',
        'min_track_size': 75,
        'subset': 'set_03'  # Set03 only - we have images for this
    }
    
    print("📋 Data Options:")
    for key, value in data_opts.items():
        print(f"  {key}: {value}")
    
    # Model options with ALL features including images
    # 'box' feature triggers attention mechanism automatically!
    model_opts = {
        'obs_input_type': ['local_box', 'local_context', 'pose', 'box', 'speed'],
        'enlarge_ratio': 1.5,
        'pred_target_type': ['crossing'],
        'obs_length': 15,
        'time_to_event': 60,
        'dataset': 'pie',
        'normalize_boxes': True
    }
    
    print("\n🧠 Model Options:")
    for key, value in model_opts.items():
        if key == 'obs_input_type':
            print(f"  {key}: {value}")
            print(f"    ⚠️  'box' feature detected → Attention enabled!")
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
    
    # Generate training data
    print("\n📊 Generating training data...")
    try:
        beh_seq_train = imdb.generate_data_trajectory_sequence('train', **data_opts)
        print(f"✓ Training data generated (before filtering)")
        print(f"  Total sequences: {len(beh_seq_train['image'])}")
        
        # Filter to keep only set03 sequences (we only have images for set03)
        print(f"\n🔍 Filtering to set03 only...")
        set03_indices = []
        for idx, img_path in enumerate(beh_seq_train['image']):
            if 'set03' in img_path or 'set_03' in img_path:
                set03_indices.append(idx)
        
        print(f"  Found {len(set03_indices)} set03 sequences out of {len(beh_seq_train['image'])}")
        
        # Filter all data to only set03
        beh_seq_train_filtered = {}
        for key in beh_seq_train.keys():
            if isinstance(beh_seq_train[key], list):
                beh_seq_train_filtered[key] = [beh_seq_train[key][i] for i in set03_indices]
            else:
                beh_seq_train_filtered[key] = beh_seq_train[key]
        
        beh_seq_train = beh_seq_train_filtered
        print(f"✓ Filtered training data")
        print(f"  Final training sequences: {len(beh_seq_train['image'])}")
        
    except Exception as e:
        print(f"✗ Error generating training data: {e}")
        return
    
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
        return
    
    # Generate test data
    print("\n📊 Generating test data...")
    try:
        beh_seq_test = imdb.generate_data_trajectory_sequence('test', **data_opts)
        print(f"✓ Test data generated (before filtering)")
        print(f"  Total sequences: {len(beh_seq_test['image'])}")
        
        # Filter to keep only set03 sequences (we only have images for set03)
        print(f"\n🔍 Filtering to set03 only...")
        set03_indices = []
        for idx, img_path in enumerate(beh_seq_test['image']):
            if 'set03' in img_path or 'set_03' in img_path:
                set03_indices.append(idx)
        
        print(f"  Found {len(set03_indices)} set03 sequences out of {len(beh_seq_test['image'])}")
        
        # Filter all data to only set03
        beh_seq_test_filtered = {}
        for key in beh_seq_test.keys():
            if isinstance(beh_seq_test[key], list):
                beh_seq_test_filtered[key] = [beh_seq_test[key][i] for i in set03_indices]
            else:
                beh_seq_test_filtered[key] = beh_seq_test[key]
        
        beh_seq_test = beh_seq_test_filtered
        print(f"✓ Filtered test data")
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
            model_path=saved_files_path,
            model_opts=model_opts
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
        return
    
    print("=" * 80)
    print("✅ Training and testing completed successfully!")


if __name__ == '__main__':
    train_set03_with_images()
