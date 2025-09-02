#!/bin/bash

# FinGPT Training Setup Script for RunPod
# One command to set everything up and start training

echo "================================================"
echo "🚀 FinGPT Training Setup for RunPod"
echo "================================================"
echo ""

# Check if we're in the right environment
if ! command -v python3 &> /dev/null; then
    echo "❌ Python3 not found. Please ensure Python is installed."
    exit 1
fi

if ! command -v nvidia-smi &> /dev/null; then
    echo "⚠️  WARNING: nvidia-smi not found. GPU may not be available."
    echo "Continuing anyway..."
else
    echo "✅ GPU Status:"
    nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader
    echo ""
fi

# Create virtual environment if it doesn't exist
if [ ! -d "venv" ]; then
    echo "📦 Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
echo "🔧 Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo "📦 Upgrading pip..."
pip install --upgrade pip -q

# Install requirements
echo "📦 Installing requirements (this takes 2-3 minutes)..."
pip install -r requirements.txt -q

# Create necessary directories
echo "📁 Creating directories..."
mkdir -p output checkpoints logs final_model cache

# Clear any previous runs
echo "🧹 Cleaning up previous runs..."
rm -f training.log

# Show system info
echo ""
echo "================================================"
echo "📊 System Information:"
echo "================================================"
python3 -c "import torch; print(f'PyTorch Version: {torch.__version__}')"
python3 -c "import torch; print(f'CUDA Available: {torch.cuda.is_available()}')"
if python3 -c "import torch; exit(0 if torch.cuda.is_available() else 1)"; then
    python3 -c "import torch; print(f'GPU: {torch.cuda.get_device_name(0)}')"
    python3 -c "import torch; print(f'GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB')"
fi
echo "================================================"
echo ""

# Start training
echo "🚀 Starting FinGPT training..."
echo "⏱️  This will take approximately 1-2 hours"
echo "📊 Monitor progress in training.log"
echo ""
echo "================================================"

# Run training
python3 train.py

# Check if training completed successfully
if [ $? -eq 0 ]; then
    echo ""
    echo "================================================"
    echo "✅ Training completed successfully!"
    echo "📁 Model saved to: ./final_model"
    echo "📊 Training log: ./training.log"
    echo "================================================"
else
    echo ""
    echo "================================================"
    echo "❌ Training failed. Check training.log for details."
    echo "================================================"
    exit 1
fi