
import gc
import re
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.distributed.tensor

from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from sparktts.models.audio_tokenizer import BiCodecTokenizer


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_MODEL = Path("Spark-TTS-0.5B/LLM")
ADAPTER = Path("spark_tts_lora_transliteration_full")
MODEL_DIR = Path("Spark-TTS-0.5B")

OUTPUT_FILE = "test_generated_speech.wav"

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

DTYPE = torch.bfloat16 if DEVICE.type == "mps" else torch.float32

print("Device:", DEVICE)
print("Dtype:", DTYPE)


# ============================================================
# 2. LOAD TOKENIZER
# ============================================================

print("\nLoading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(ADAPTER)

print("Tokenizer loaded.")
print("Vocabulary:", len(tokenizer))


# ============================================================
# 3. LOAD BASE MODEL
# ============================================================

print("\nLoading Spark-TTS base model...")

base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    torch_dtype=DTYPE,
    low_cpu_mem_usage=True,
)

print("Base model loaded.")


# ============================================================
# 4. ATTACH LORA ADAPTER
# ============================================================

print("\nAttaching Khmer LoRA adapter...")

model = PeftModel.from_pretrained(
    base_model,
    ADAPTER,
    is_trainable=False,
)

model.to(DEVICE)
model.eval()

print("LoRA adapter attached.")
print("Model device:", next(model.parameters()).device)


# ============================================================
# 5. LOAD BICODEC TOKENIZER
# ============================================================

print("\nLoading BiCodec...")

audio_tokenizer = BiCodecTokenizer(
    model_dir=MODEL_DIR,
    device=torch.device("cpu"),
)

audio_tokenizer.model.eval()
audio_tokenizer.feature_extractor.eval()

print("BiCodec loaded on CPU.")


# ============================================================
# 6. GENERATE SPEECH
# ============================================================

@torch.inference_mode()
def generate_speech_from_text(
    text: str,
    temperature: float = 0.8,
    top_k: int = 50,
    top_p: float = 1.0,
    max_new_audio_tokens: int = 2048,
) -> np.ndarray:

    prompt = (
        "<|task_tts|>"
        "<|start_content|>"
        + text
        + "<|end_content|>"
        "<|start_global_token|>"
    )

    model_inputs = tokenizer(
        [prompt],
        return_tensors="pt",
    ).to(DEVICE)

    max_attempts = 5
    last_global_count = None

    for attempt in range(1, max_attempts + 1):

        print(
            f"\nGenerating speech tokens "
            f"(attempt {attempt}/{max_attempts})..."
        )

        generated_ids = model.generate(
            **model_inputs,
            max_new_tokens=max_new_audio_tokens,
            do_sample=True,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )

        generated_ids_trimmed = generated_ids[
            :, model_inputs.input_ids.shape[1]:
        ]

        generated_text = tokenizer.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=False,
        )[0]

        semantic_matches = re.findall(
            r"<\|bicodec_semantic_(\d+)\|>",
            generated_text,
        )

        global_matches = re.findall(
            r"<\|bicodec_global_(\d+)\|>",
            generated_text,
        )

        if not semantic_matches:
            raise RuntimeError(
                "No semantic tokens were generated."
            )

        if not global_matches:
            raise RuntimeError(
                "No global speaker tokens were generated."
            )

        semantic_ids = torch.tensor(
            [int(x) for x in semantic_matches],
            dtype=torch.long,
        ).unsqueeze(0)

        global_ids = torch.tensor(
            [int(x) for x in global_matches],
            dtype=torch.long,
        ).unsqueeze(0)

        print("Semantic tokens:", semantic_ids.shape[1])
        print("Global tokens:", global_ids.shape[1])

        if global_ids.shape[1] != 32:
            last_global_count = global_ids.shape[1]
            print("Incorrect global token count. Retrying...")
            del generated_ids
            del generated_ids_trimmed
            gc.collect()
            continue

        print("\nDetokenizing audio...")

        waveform = audio_tokenizer.detokenize(
            global_ids,
            semantic_ids,
        )

        print("Audio generation successful!")

        return np.asarray(waveform, dtype=np.float32).squeeze()

    raise RuntimeError(
        f"Could not generate exactly 32 global tokens "
        f"after {max_attempts} attempts. "
        f"Last count: {last_global_count}"
    )


# ============================================================
# 7. RUN TEST
# ============================================================

if __name__ == "__main__":

    input_text = input("\nEnter Khmer text: ").strip()

    if not input_text:
        raise ValueError("Please enter some Khmer text.")

    print("\nInput:", input_text)

    waveform = generate_speech_from_text(input_text)

    sample_rate = audio_tokenizer.config["sample_rate"]

    sf.write(
        OUTPUT_FILE,
        waveform,
        sample_rate,
    )

    print("\n================================")
    print("SPEECH GENERATION COMPLETED")
    print("================================")
    print("Output:", OUTPUT_FILE)
    print("Sample rate:", sample_rate)
    print("Duration:", round(len(waveform) / sample_rate, 2), "seconds")
