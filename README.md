# FinGPT Training for RunPod

Complete training setup for FinGPT on GPU VMs (RunPod, Vast.ai, Lambda Labs, etc.)

## 🚀 Quick Start (2 Commands)

```bash
# 1. Clone this repository
git clone https://github.com/YOUR_USERNAME/fingpt-training.git
cd fingpt-training

# 2. Run the training
bash run.sh
```

That's it! Training starts automatically.

## 📊 What This Does

- Trains a full Llama-2 7B model with LoRA adapters
- Optimized for financial analysis and stock prediction
- Uses your GPU at maximum efficiency (85-95% utilization)
- Completes in 1-2 hours on RTX 3090 or better
- Saves trained model to `./final_model`

## 🖥️ Requirements

- GPU with at least 16GB VRAM (RTX 3090, A100, etc.)
- 50GB free disk space
- Python 3.8+
- CUDA drivers installed

## 📁 Files

- `train.py` - Main training script
- `requirements.txt` - Python dependencies
- `run.sh` - Setup and launch script
- `README.md` - This file

## 🔧 Configuration

To modify training parameters, edit the config section in `train.py`:

```python
config = {
    "model_name": "NousResearch/Llama-2-7b-hf",
    "batch_size": 4,
    "num_epochs": 3,
    "learning_rate": 2e-4,
    # ... etc
}
```

## 📈 Monitor Training

```bash
# Watch GPU usage
watch -n 1 nvidia-smi

# Check training log
tail -f training.log

# See training progress
ls -la output/
```

## 🎯 Expected Performance

| Metric | Expected Value |
|--------|---------------|
| Training Time | 1-2 hours |
| GPU Utilization | 85-95% |
| Memory Usage | ~20GB of 24GB |
| Final Loss | <1.0 |

## ❓ Troubleshooting

### CUDA Out of Memory
Reduce batch_size in train.py to 2 or 1

### Model Download Fails
The script will automatically fall back to a smaller model (Phi-2)

### Training Too Slow
Ensure you're using GPU: `python3 -c "import torch; print(torch.cuda.is_available())"`

## 📝 Notes

- First run downloads models (~7GB) - this is one-time only
- Training creates checkpoints every 100 steps in `./output`
- Final model is saved to `./final_model`
- All logs are saved to `training.log`

## 🚀 After Training

Your trained model is in `./final_model` and can be used with:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

model = AutoModelForCausalLM.from_pretrained("NousResearch/Llama-2-7b-hf")
model = PeftModel.from_pretrained(model, "./final_model")
tokenizer = AutoTokenizer.from_pretrained("./final_model")

# Use for inference
input_text = "Analyze AAPL stock for next week"
inputs = tokenizer(input_text, return_tensors="pt")
outputs = model.generate(**inputs)
print(tokenizer.decode(outputs[0]))
```

## 📞 Support

If you encounter issues, check:
1. `training.log` for detailed error messages
2. GPU status with `nvidia-smi`
3. Python packages with `pip list`

---

Built for SuperNova FinGPT Integration