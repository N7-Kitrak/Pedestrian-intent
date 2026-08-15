#!/usr/bin/env python
"""
Training script for SF-GRU with Attention Mechanism on PIE Dataset - Set 03

This script trains the SF-GRU model with attention on bounding box concatenation
using Set 03 from the PIE dataset.
"""

import os
import sys
from sf_gru import SFGRU
from pie_data import PIE

def train_set03():
    """
    Train SF-GRU model with attention on Set 03 of PIE dataset
    """
    print("=" * 80)
    print("SF-GRU Training with Attention Mechanism - PIE Set 03")
    print("=" * 80)
    
    # Set the path to the PIE dataset
    # Update this path to your actual dataset location
    dataset_path = '/home/kartikagrawal/Spring26/mmml/Dataset'
    
    print(f"\n📁 Dataset path: {dataset_path}")
    print(f"📊 Training on: Set 03")
    print(f"✨ Model: SF-GRU with Attention on Bounding Box Concatenation")
    
    # Initialize the dataset
    print("\n⏳ Initializing PIE dataset...")
    try:
        imdb = PIE(data_path=dataset_path)
        print("✓ Dataset initialized successfully")
    except Exception as e:
        print(f"✗ Error initializing dataset: {e}")
        return False
    
    # Data options - configure for Set 03
    # Note: Using default split which works with all features
    data_opts = {
        'fstride': 1,                    # Frame stride
        'data_split_type': 'default',    # Use default split
        'seq_type': 'crossing',          # Sequence type
        'min_track_size': 75             # Min track size: obs_length(15) + tte(60) = 75
    }
    
    print("\n📋 Data Options:")
    for key, value in data_opts.items():
        print(f"  {key}: {value}")
    
    # Model options with attention on 'box' feature
    # Note: Using only features available for all sets (no image-based features)
    model_opts = {
        'obs_input_type': ['pose', 'box', 'speed'],
        # Removed 'local_box' and 'local_context' since we only have images for set03
        # 'box' feature triggers attention mechanism automatically!
        'enlarge_ratio': 1.5,
        'pred_target_type': ['crossing'],
        'obs_length': 15,                # Observation length
        'time_to_event': 60,             # Time to event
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
        return False
    
    # Generate training data
    print("\n📊 Generating training data...")
    try:
        beh_seq_train = imdb.generate_data_trajectory_sequence('train', **data_opts)
        print(f"✓ Training data generated")
        print(f"  Total training sequences: {len(beh_seq_train['image'])}")
    except Exception as e:
        print(f"✗ Error generating training data: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Train the model
    print("\n🚀 Starting training...")
    print("=" * 80)
    try:
        saved_files_path = method_class.train(
            beh_seq_train, 
            model_opts=model_opts,
            epochs=50,           # Number of epochs
            batch_size=32        # Batch size
        )
        print("=" * 80)
        print(f"✓ Training completed successfully!")
        print(f"  Model saved to: {saved_files_path}")
    except Exception as e:
        print(f"✗ Error during training: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Generate test data
    print("\n📊 Generating test data...")
    try:
        beh_seq_test = imdb.generate_data_trajectory_sequence('test', **data_opts)
        print(f"✓ Test data generated")
        print(f"  Total test sequences: {len(beh_seq_test['image'])}")
    except Exception as e:
        print(f"✗ Error generating test data: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Test the model
    print("\n🧪 Starting testing...")
    print("=" * 80)
    try:
        acc, auc, f1, precision, recall = method_class.test(
            beh_seq_test, 
            saved_files_path
        )
        print("=" * 80)
        print("✓ Testing completed successfully!")
        print("\n📈 Results:")
        print(f"  Accuracy:  {acc:.4f}")
        print(f"  AUC:       {auc:.4f}")
        print(f"  F1 Score:  {f1:.4f}")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall:    {recall:.4f}")
    except Exception as e:
        print(f"✗ Error during testing: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    print("\n" + "=" * 80)
    print("✅ Training and testing completed successfully!")
    print("=" * 80)
    return True

if __name__ == '__main__':
    success = train_set03()
    sys.exit(0 if success else 1)
