# training/train_cpu_small.py
import os
from pathlib import Path
import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

# ===============================
# PATHS
# ===============================
BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_NAME = os.environ.get(
    "BASE_MODEL",
    "distilgpt2"  # CPU-friendly small model
)

TRAIN_FILE = os.environ.get(
    "TRAIN_FILE",
    str(BASE_DIR / "data" / "train.jsonl")
)

OUTPUT_DIR = os.environ.get(
    "OUTPUT_DIR",
    str(BASE_DIR / "models" / "cpu-small-lora")
)

# ===============================
# TRAINING PARAMETERS
# ===============================
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", 1))
GRAD_ACCUM = int(os.environ.get("GRAD_ACCUM", 8))
EPOCHS = int(os.environ.get("EPOCHS", 2))
MAX_LENGTH = int(os.environ.get("MAX_LENGTH", 256))
LR = float(os.environ.get("LR", 5e-4))
SEED = 42
torch.manual_seed(SEED)

# ===============================
# TOKENIZER
# ===============================
print(f"🔹 Loading tokenizer: {MODEL_NAME}")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

# ===============================
# MODEL (CPU only)
# ===============================
print(f"🔹 Loading model: {MODEL_NAME}")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    device_map={"": "cpu"},  # CPU-only
)
model.config.use_cache = False
model.gradient_checkpointing_enable()

# Prepare for LoRA training
model = prepare_model_for_kbit_training(model)

# ===============================
# LORA CONFIG
# ===============================
lora_config = LoraConfig(
    r=8,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=["c_attn"],  # distilgpt2 attention projection
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# ===============================
# DATASET
# ===============================
print(f"🔹 Loading dataset: {TRAIN_FILE}")
dataset = load_dataset("json", data_files=TRAIN_FILE, split="train")

def format_and_tokenize(example):
    tokenized = tokenizer(
        example["text"],
        truncation=True,
        max_length=MAX_LENGTH,
        padding="max_length",
    )
    tokenized["labels"] = tokenized["input_ids"].copy()
    return tokenized


dataset = dataset.map(
    format_and_tokenize,
    remove_columns=dataset.column_names,
    desc="Tokenizing dataset"
)

data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False,
)

# ===============================
# TRAINING ARGUMENTS
# ===============================
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GRAD_ACCUM,
    num_train_epochs=EPOCHS,
    learning_rate=LR,
    warmup_ratio=0.03,
    logging_steps=10,
    save_steps=100,
    save_total_limit=2,
    fp16=False,   # CPU only
    bf16=False,
    optim="adamw_torch",
    report_to="none",
    remove_unused_columns=False,
    dataloader_pin_memory=False,
    seed=SEED,
)

# ===============================
# TRAINER
# ===============================
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    data_collator=data_collator,
)

# ===============================
# TRAIN
# ===============================
if __name__ == "__main__":
    print("🚀 Starting CPU-only LoRA fine-tuning...")
    trainer.train()

    print("💾 Saving LoRA adapter + tokenizer...")
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    print(f"✅ Training complete.\n📂 Saved at: {OUTPUT_DIR}")
