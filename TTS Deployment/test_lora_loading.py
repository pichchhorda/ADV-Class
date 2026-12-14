
import torch
import torch.distributed.tensor
from pathlib import Path
from transformers import AutoModelForCausalLM
from peft import PeftModel

BASE_MODEL = Path("Spark-TTS-0.5B/LLM")
ADAPTER = Path("spark_tts_lora_transliteration_full")

device = "mps" if torch.backends.mps.is_available() else "cpu"
dtype = torch.bfloat16 if device == "mps" else torch.float32

print("Device:", device)
print("Dtype:", dtype)

print("\n[1/3] Loading base Qwen2 model...")

base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    torch_dtype=dtype,
    low_cpu_mem_usage=True,
)

print("Base model loaded.")

print("\n[2/3] Attaching Khmer LoRA adapter...")

model = PeftModel.from_pretrained(
    base_model,
    ADAPTER,
    is_trainable=False,
)

print("LoRA adapter attached.")

print("\n[3/3] Moving model to device...")

model.to(device)
model.eval()

print("Model device:", next(model.parameters()).device)
print("Model dtype:", next(model.parameters()).dtype)

embedding = model.base_model.model.model.embed_tokens.weight

print("Embedding shape:", tuple(embedding.shape))
print("Embedding device:", embedding.device)

print("\nSUCCESS: Base model and Khmer LoRA adapter loaded.")
