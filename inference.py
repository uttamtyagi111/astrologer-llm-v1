from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

model_name = r"C:\Users\WGTS9022\Desktop\Projects\astrologer-llm-v1\models\cpu-small-lora"
base_model = "distilgpt2"

# Load tokenizer and base model
tokenizer = AutoTokenizer.from_pretrained(base_model)
model = AutoModelForCausalLM.from_pretrained(base_model)

# Load the LoRA adapter
model = PeftModel.from_pretrained(model, model_name)

# Prompt for generation
prompt = "### Instruction:\nWhat does Mercury represent according to Vedic astrology?\n\n### Response:\n"
inputs = tokenizer(prompt, return_tensors="pt")

# Generate output
output = model.generate(
    **inputs,
    max_new_tokens=120,
    do_sample=True,       # Enable sampling instead of greedy decoding
    top_k=80,             # Consider top 50 tokens at each step
    top_p=0.9,           # Nucleus sampling
    temperature=0.7,      # Control randomness
    repetition_penalty=1.2, # Penalize repetition
)

# Decode and print
print(tokenizer.decode(output[0], skip_special_tokens=True))
