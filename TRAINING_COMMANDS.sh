#!/bin/bash
# Training commands for SF-GRU with Attention Mechanism on Set 03

echo "╔════════════════════════════════════════════════════════════════╗"
echo "║  SF-GRU with Attention - Training on Set 03                   ║"
echo "╚════════════════════════════════════════════════════════════════╝"
echo

# Command 1: Simple training (recommended for first run)
echo "📌 Command 1: Simple training with default settings"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo
echo "cd /home/kartikagrawal/Spring26/mmml/SF-GRU"
echo "python train_set03.py"
echo

# Command 2: Training with output logging
echo "📌 Command 2: Training with output saved to file"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo
echo "cd /home/kartikagrawal/Spring26/mmml/SF-GRU"
echo "python train_set03.py 2>&1 | tee training_set03.log"
echo

# Command 3: Background training with nohup
echo "📌 Command 3: Background training (won't stop when terminal closes)"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo
echo "cd /home/kartikagrawal/Spring26/mmml/SF-GRU"
echo "nohup python train_set03.py > training_set03.log 2>&1 &"
echo

# Command 4: Check training progress
echo "📌 Command 4: Monitor training progress"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo
echo "tail -f training_set03.log"
echo

echo "╔════════════════════════════════════════════════════════════════╗"
echo "║  What to Expect                                                ║"
echo "╚════════════════════════════════════════════════════════════════╝"
echo
echo "  ✓ Model initialization"
echo "  ✓ Data loading from Set 03"
echo "  ✓ 50 epochs of training"
echo "  ✓ Testing phase"
echo "  ✓ Results: Accuracy, AUC, F1, Precision, Recall"
echo
echo "⏱️  Expected time: ~30-60 minutes depending on hardware"
echo
