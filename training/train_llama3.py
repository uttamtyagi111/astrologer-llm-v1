# training/train_llama3.py
import os
import json
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, DataCollatorForLanguageModeling
from transformers import Trainer, TrainingArguments
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
import torch

# -------- USER SETTINGS ----------
MODEL_NAME = os.environ.get("BASE_MODEL", "meta-llama/Meta-Llama-3-8B")
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "./models/checkpoints/llama3-astro")
TRAIN_FILE = os.environ.get("TRAIN_FILE", "./data/train.jsonl")
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", 1))
EPOCHS = int(os.environ.get("EPOCHS", 2))
MAX_LENGTH = int(os.environ.get("MAX_LENGTH", 512))
LR = float(os.environ.get("LR", 2e-4))
# ----------------------------------

print("Loading tokenizer and model:", MODEL_NAME)
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
# ensure pad token
if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token

# Load model in 4-bit for QLoRA
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    load_in_4bit=True,
    device_map="auto",
    trust_remote_code=True
)

model = prepare_model_for_kbit_training(model)

# PEFT LoRA config
peft_config = LoraConfig(
    r=8,
    lora_alpha=32,
    target_modules=["q_proj","k_proj","v_proj","o_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

model = get_peft_model(model, peft_config)

# Dataset
ds = load_dataset("json", data_files=TRAIN_FILE, split="train")
def tokenize(example):
    text = f"### Instruction:\n{example['instruction']}\n### Response:\n{example['response']}\n"
    tok = tokenizer(text, truncation=True, padding='max_length', max_length=MAX_LENGTH)
    tok["labels"] = tok["input_ids"].copy()
    return tok

ds = ds.map(tokenize, remove_columns=ds.column_names, batched=False)

data_collator = DataCollatorForLanguageModeling(tokenizer, mlm=False)

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=16,
    num_train_epochs=EPOCHS,
    learning_rate=LR,
    fp16=True,
    logging_steps=50,
    save_strategy="steps",
    save_steps=500,
    save_total_limit=3,
    remove_unused_columns=False,
    ddp_find_unused_parameters=False
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=ds,
    data_collator=data_collator
)

if __name__ == "__main__":
    trainer.train()
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print("Training finished. Saved to", OUTPUT_DIR)
