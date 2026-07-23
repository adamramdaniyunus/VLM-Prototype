"""Centralized configuration: paths, device, and dtype.

Every other file reads its settings from here, so changing a path or the
device only needs to happen in one place.
"""

import os
import torch

# --- Paths ---
# All paths are relative to this file's location, so they don't depend on
# which directory you run the script from.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

PROJECT_FOLDER = os.path.join(BASE_DIR, "model_checkpoints")
PROJECTOR_PATH = os.path.join(PROJECT_FOLDER, "projector_weights.pth")
HF_CACHE_DIR = os.path.join(PROJECT_FOLDER, "hf_models")
BASE_IMAGE_PATH = os.path.join(BASE_DIR, "Datasets", "datasets-gambar")

# Make sure the folders exist
os.makedirs(PROJECT_FOLDER, exist_ok=True)
os.makedirs(HF_CACHE_DIR, exist_ok=True)

# --- Device (CUDA -> MPS/Apple Silicon -> CPU) ---
if torch.cuda.is_available():
    DEVICE = "cuda"
elif torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"

# float16 is only safe on CUDA; use float32 on MPS/CPU to avoid NaN/errors
MODEL_DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32

# --- Model IDs ---
MODEL_ID_CLIP = "openai/clip-vit-base-patch32"
MODEL_ID_QWEN = "Qwen/Qwen2.5-1.5B-Instruct"

# --- Dataset ---
# Mapping: folder name (relative to BASE_IMAGE_PATH) -> class label.
# Folders can be nested, e.g. "lion/asiatic": "Lion".
CLASS_FOLDERS = {
    "cat": "Cat",
    "dog": "Dog",
    "tiger": "Tiger",
}

# Image extensions treated as valid
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")
