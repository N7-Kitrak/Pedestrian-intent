#!/usr/bin/env python
"""
Debug script to check image paths in the dataset
"""

import os
from pie_data import PIE

dataset_path = '/home/kartikagrawal/Spring26/mmml/Dataset'

imdb = PIE(data_path=dataset_path)

data_opts = {
    'fstride': 1,
    'data_split_type': 'default',
    'seq_type': 'crossing',
    'min_track_size': 75
}

print("Generating training data to check paths...")
beh_seq_train = imdb.generate_data_trajectory_sequence('train', **data_opts)

print(f"\nTotal sequences: {len(beh_seq_train['image'])}")
print("\nFirst 5 image paths:")
for i in range(min(5, len(beh_seq_train['image']))):
    print(f"  {i}: {beh_seq_train['image'][i][0]}")

print("\nChecking for set patterns:")
set01_count = sum(1 for seq in beh_seq_train['image'] if any('set01' in img or 'set_01' in img for img in seq))
set02_count = sum(1 for seq in beh_seq_train['image'] if any('set02' in img or 'set_02' in img for img in seq))
set03_count = sum(1 for seq in beh_seq_train['image'] if any('set03' in img or 'set_03' in img for img in seq))
set04_count = sum(1 for seq in beh_seq_train['image'] if any('set04' in img or 'set_04' in img for img in seq))
set05_count = sum(1 for seq in beh_seq_train['image'] if any('set05' in img or 'set_05' in img for img in seq))
set06_count = sum(1 for seq in beh_seq_train['image'] if any('set06' in img or 'set_06' in img for img in seq))

print(f"set01: {set01_count}")
print(f"set02: {set02_count}")
print(f"set03: {set03_count}")
print(f"set04: {set04_count}")
print(f"set05: {set05_count}")
print(f"set06: {set06_count}")
