# pip install torch transformers sentencepiece
# pip install accelerate
# It will impor 3 model first
# model-00001-of-00003.safetensors:   0%|                                                                           | 0.00/4.95G [00:00<?, ?B/s]
# model-00002-of-00003.safetensors:   0%|                                                                           | 0.00/5.00G [00:00<?, ?B/s] 
# model-00003-of-00003.safetensors:   0%|                                                                           | 0.00/4.55G [00:00<?, ?B/s] 
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

# 1. Load tokenizer
model_name = "mistralai/Mistral-7B-v0.3"
tokenizer = AutoTokenizer.from_pretrained(model_name)

# 2. Load model on CPU only
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float32,
    device_map="cpu"
)

# 3. Your question
prompt = "Explain machine learning in simple words."

# 4. Tokenize
inputs = tokenizer(prompt, return_tensors="pt")

# 5. Generate response
with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=100
    )

# 6. Decode result
answer = tokenizer.decode(outputs[0], skip_special_tokens=True)
print("\nAnswer:")
print(answer)
