#!/usr/bin/env python3
"""
FinGPT Full Training Script - Production Version
Optimized for RunPod GPU Training
"""

import os
import sys
import json
import torch
import logging
from datetime import datetime
from pathlib import Path

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('training.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def main():
    logger.info("="*60)
    logger.info("🚀 FinGPT Full Training Script Starting")
    logger.info("="*60)
    
    # Check GPU
    if not torch.cuda.is_available():
        logger.error("❌ No GPU detected! Exiting...")
        sys.exit(1)
    
    gpu_name = torch.cuda.get_device_name(0)
    gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
    logger.info(f"✅ GPU Found: {gpu_name}")
    logger.info(f"✅ GPU Memory: {gpu_memory:.2f} GB")
    
    # Clear GPU cache
    torch.cuda.empty_cache()
    
    # Import required libraries
    logger.info("\n📦 Loading libraries...")
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        TrainingArguments,
        Trainer,
        DataCollatorForLanguageModeling
    )
    from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training
    from datasets import Dataset
    
    # Create directories
    for directory in ["output", "checkpoints", "logs", "final_model"]:
        Path(directory).mkdir(exist_ok=True)
    
    # Training configuration
    config = {
        "model_name": "NousResearch/Llama-2-7b-hf",  # No auth required
        "use_8bit": True,
        "batch_size": 4,
        "gradient_accumulation": 4,
        "num_epochs": 3,
        "learning_rate": 2e-4,
        "max_length": 2048,
        "warmup_ratio": 0.03,
        "save_steps": 100,
        "logging_steps": 10
    }
    
    logger.info("\n📊 Configuration:")
    for key, value in config.items():
        logger.info(f"  {key}: {value}")
    
    # Load model
    logger.info("\n🤖 Loading Llama-2 7B model (this takes 2-3 minutes)...")
    try:
        model = AutoModelForCausalLM.from_pretrained(
            config["model_name"],
            load_in_8bit=config["use_8bit"],
            device_map="auto",
            torch_dtype=torch.float16,
            trust_remote_code=True,
            cache_dir="./cache"
        )
        logger.info("✅ Model loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        logger.info("Trying alternative: microsoft/phi-2")
        model = AutoModelForCausalLM.from_pretrained(
            "microsoft/phi-2",
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
            cache_dir="./cache"
        )
        config["model_name"] = "microsoft/phi-2"
    
    # Load tokenizer
    logger.info("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        config["model_name"],
        trust_remote_code=True,
        cache_dir="./cache"
    )
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    
    # Prepare model for training
    model = prepare_model_for_kbit_training(model)
    
    # Setup LoRA
    logger.info("\n🔧 Configuring LoRA...")
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
        bias="none"
    )
    
    model = get_peft_model(model, lora_config)
    trainable, total = model.get_nb_trainable_parameters()
    logger.info(f"✅ Trainable parameters: {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)")
    
    # Create training data
    logger.info("\n📝 Creating training dataset...")
    
    # Generate comprehensive training samples
    training_texts = []
    
    # Stock analysis samples
    stocks = ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA", "META", "NVDA", "AMD", "SPY", "QQQ"]
    templates = [
        "Analyze {stock} for next week's performance based on technical indicators",
        "Predict {stock} price movement considering current market conditions",
        "Evaluate {stock} fundamentals and provide investment outlook",
        "Generate trading signals for {stock} based on momentum indicators",
        "Assess risk-reward ratio for {stock} position entry"
    ]
    
    for stock in stocks:
        for template in templates:
            instruction = template.format(stock=stock)
            response = f"Based on comprehensive analysis of {stock}: Technical indicators show strong momentum with RSI at favorable levels. "
            response += f"Support and resistance levels identified. Volume analysis suggests institutional interest. "
            response += f"Risk factors include market volatility and sector rotation. Overall outlook is cautiously optimistic with "
            response += f"target price levels established and stop-loss recommendations in place."
            
            full_text = f"### Instruction: {instruction}\n### Response: {response}"
            training_texts.append(full_text)
    
    # Add market analysis samples
    market_samples = [
        {
            "instruction": "Analyze current market sentiment and provide trading recommendations",
            "response": "Market sentiment analysis reveals mixed conditions with bullish bias in technology sector. VIX levels suggest moderate volatility. Recommendation: Maintain defensive positioning while selectively adding quality growth names on pullbacks."
        },
        {
            "instruction": "Evaluate sector rotation patterns and identify opportunities",
            "response": "Sector rotation analysis shows movement from growth to value stocks. Energy and financials showing strength while technology consolidates. Consider rebalancing portfolio to capture rotation trends while maintaining core positions."
        },
        {
            "instruction": "Perform risk assessment for current portfolio allocation",
            "response": "Portfolio risk assessment indicates moderate exposure to market volatility. Diversification across sectors provides downside protection. Consider hedging strategies if volatility increases beyond current levels."
        }
    ] * 10  # Repeat for more samples
    
    for sample in market_samples:
        full_text = f"### Instruction: {sample['instruction']}\n### Response: {sample['response']}"
        training_texts.append(full_text)
    
    logger.info(f"✅ Created {len(training_texts)} training samples")
    
    # Create dataset
    dataset = Dataset.from_dict({"text": training_texts})
    
    # Tokenize dataset
    def tokenize_function(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            padding="max_length",
            max_length=config["max_length"]
        )
    
    logger.info("Tokenizing dataset...")
    tokenized_dataset = dataset.map(tokenize_function, batched=True, remove_columns=["text"])
    
    # Split dataset
    split_dataset = tokenized_dataset.train_test_split(test_size=0.1, seed=42)
    train_dataset = split_dataset["train"]
    eval_dataset = split_dataset["test"]
    
    logger.info(f"✅ Train samples: {len(train_dataset)}, Eval samples: {len(eval_dataset)}")
    
    # Training arguments
    logger.info("\n⚙️ Setting up training configuration...")
    training_args = TrainingArguments(
        output_dir="./output",
        num_train_epochs=config["num_epochs"],
        per_device_train_batch_size=config["batch_size"],
        gradient_accumulation_steps=config["gradient_accumulation"],
        warmup_ratio=config["warmup_ratio"],
        learning_rate=config["learning_rate"],
        fp16=True,
        logging_dir="./logs",
        logging_steps=config["logging_steps"],
        save_steps=config["save_steps"],
        eval_steps=config["save_steps"],
        evaluation_strategy="steps",
        save_strategy="steps",
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="loss",
        greater_is_better=False,
        gradient_checkpointing=True,
        optim="paged_adamw_8bit",
        report_to="none",
        dataloader_num_workers=2,
        remove_unused_columns=False
    )
    
    # Data collator
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False
    )
    
    # Create trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )
    
    # Monitor GPU before training
    logger.info(f"\n💾 GPU Memory before training: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
    
    # Start training
    logger.info("\n" + "="*60)
    logger.info("🚀 STARTING TRAINING")
    logger.info(f"⏱️  Estimated time: 1-2 hours for {config['num_epochs']} epochs")
    logger.info("="*60 + "\n")
    
    try:
        # Train
        train_result = trainer.train()
        
        # Save model
        logger.info("\n💾 Saving final model...")
        trainer.save_model("./final_model")
        tokenizer.save_pretrained("./final_model")
        
        # Save training results
        with open("./final_model/training_results.json", "w") as f:
            json.dump({
                "final_loss": float(train_result.training_loss),
                "epochs": config["num_epochs"],
                "total_samples": len(train_dataset),
                "model": config["model_name"],
                "completed_at": datetime.now().isoformat(),
                "gpu_used": gpu_name,
                "max_memory_gb": float(torch.cuda.max_memory_allocated() / 1024**3)
            }, f, indent=2)
        
        logger.info("\n" + "="*60)
        logger.info("✅ TRAINING COMPLETED SUCCESSFULLY!")
        logger.info(f"📁 Model saved to: ./final_model")
        logger.info(f"📊 Final loss: {train_result.training_loss:.4f}")
        logger.info(f"💾 Max GPU memory used: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB")
        logger.info("="*60)
        
    except Exception as e:
        logger.error(f"\n❌ Training failed: {e}")
        logger.info("Saving emergency checkpoint...")
        trainer.save_model("./emergency_checkpoint")
        raise e
    
    logger.info("\n🎉 All done! Your FinGPT model is ready for deployment!")

if __name__ == "__main__":
    main()