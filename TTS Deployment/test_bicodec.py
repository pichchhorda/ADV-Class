
import torch
from pathlib import Path
from sparktts.models.audio_tokenizer import BiCodecTokenizer

MODEL_DIR = Path("Spark-TTS-0.5B")

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

print("Device:", device)
print("\n[1/2] Loading BiCodec and Wav2Vec2...")

tokenizer = BiCodecTokenizer(
    model_dir=MODEL_DIR,
    device=device,
)

print("\n[2/2] Checking loaded components...")

print("BiCodec:", type(tokenizer.model).__name__)
print("BiCodec device:", next(tokenizer.model.parameters()).device)

print("Wav2Vec2:", type(tokenizer.feature_extractor).__name__)
print("Wav2Vec2 device:", next(tokenizer.feature_extractor.parameters()).device)

print("\nSUCCESS: Audio tokenizer loaded.")
