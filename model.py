"""Model loading (CLIP + Qwen + projector) and the vision_encoder function.

This file is responsible for setting up all the models. Other files
(infer.py, train.py) just `from model import ...` without reloading.
"""

import os
import torch
import torch.nn as nn
from PIL import Image
from transformers import CLIPProcessor, CLIPModel, AutoTokenizer, AutoModelForCausalLM

import config


def load_models():
    """Load CLIP, Qwen, and the projector. Return them as a dict."""
    print(f"Using device: {config.DEVICE} (dtype: {config.MODEL_DTYPE})")
    print(f"Model cache location: {config.HF_CACHE_DIR}")

    # --- CLIP ---
    clip_processor = CLIPProcessor.from_pretrained(
        config.MODEL_ID_CLIP, cache_dir=config.HF_CACHE_DIR
    )
    clip_model = CLIPModel.from_pretrained(
        config.MODEL_ID_CLIP, cache_dir=config.HF_CACHE_DIR
    ).to(config.DEVICE)

    # --- Qwen ---
    # device_map="auto" is CUDA-only (needs accelerate); locally use .to()
    qwen_tokenizer = AutoTokenizer.from_pretrained(
        config.MODEL_ID_QWEN, cache_dir=config.HF_CACHE_DIR
    )
    if config.DEVICE == "cuda":
        qwen_model = AutoModelForCausalLM.from_pretrained(
            config.MODEL_ID_QWEN,
            torch_dtype=config.MODEL_DTYPE,
            device_map="auto",
            cache_dir=config.HF_CACHE_DIR,
        )
    else:
        qwen_model = AutoModelForCausalLM.from_pretrained(
            config.MODEL_ID_QWEN,
            torch_dtype=config.MODEL_DTYPE,
            cache_dir=config.HF_CACHE_DIR,
        ).to(config.DEVICE)

    # --- Projector (768 -> 1536) ---
    projector = nn.Linear(768, 1536).to(config.DEVICE)
    if os.path.exists(config.PROJECTOR_PATH):
        projector.load_state_dict(
            torch.load(config.PROJECTOR_PATH, map_location=config.DEVICE)
        )
        print("Projector weights loaded.")
    else:
        print("New projector initialized.")

    return {
        "clip_processor": clip_processor,
        "clip_model": clip_model,
        "qwen_tokenizer": qwen_tokenizer,
        "qwen_model": qwen_model,
        "projector": projector,
    }


def vision_encoder(image_path, clip_processor, clip_model, projector):
    """Turn an image into a visual embedding."""
    image = Image.open(image_path).convert("RGB")
    inputs = clip_processor(
        images=image,
        return_tensors="pt",
        size={"height": 224, "width": 224},
    ).to(config.DEVICE)
    with torch.no_grad():
        vision_outputs = clip_model.vision_model(**inputs)
        image_features = vision_outputs.pooler_output
    return projector(image_features)
