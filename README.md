# VLM-Prototype — Vision Encoder (CLIP + Qwen + Projector)

A small vision-language experiment: a CLIP image encoder is connected to a
Qwen language model through a trainable **projector** layer that maps CLIP's
768-d visual features into Qwen's 1536-d embedding space. Given an image, the
model predicts a class label.

## Project structure

```
prot-vlm/
├── config.py          # Central settings: paths, device, dtype, class folders
├── model.py           # load_models() + vision_encoder()  ← model loading
├── infer.py           # test_projector()  — predict one image
├── train.py           # retrain_projector() + save_trained_projector()
├── dataset.py         # build_dataset() + balanced_dataset()
├── main.py            # CLI entry point
├── requirements.txt
│
├── Datasets/
│   └── datasets-gambar/       # ← put your image dataset here
│       ├── goat/*.jpg
│       ├── camel/*.jpg
│       ├── bull/*.jpg
│       └── cow/*.jpg
│
└── model_checkpoints/         # ← put your trained model here
    ├── projector_weights.pth  # trained projector (from Drive, optional)
    └── hf_models/             # HuggingFace cache (auto-downloaded)
```

## Setup

```bash
# (recommended) create a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# install dependencies
pip install -r requirements.txt
```

The code auto-detects your hardware: **CUDA → Apple Silicon (MPS) → CPU**.
On Mac/CPU it runs in float32; on an NVIDIA GPU it uses float16.

## Usage

All commands go through `main.py`.

```bash
# 1. Just check that all models load correctly
python3 main.py load

# 2. Predict the class of a single image
#    --image is relative to Datasets/datasets-gambar/ (or an absolute path)
python3 main.py test --image goat/1.jpg

# 3. Build a dataset JSON from the image folders
python3 main.py build-data --out train_data.json
python3 main.py build-data --out train_data.json --balance --per-class 45

# 4. Train the projector
#    a) directly from the image folders in config.CLASS_FOLDERS:
python3 main.py train --balance --per-class 45 --epochs 5 --lr 1e-5
#    b) or from a prepared JSON file:
python3 main.py train --data train_data.json --epochs 5
```

### Training data format (JSON)

```json
[
  {"image": "goat/1.jpg", "answer": "Goat"},
  {"image": "cow/2.jpg",  "answer": "Cow"}
]
```

`image` is a path relative to `Datasets/datasets-gambar/`; `answer` is the label.

## Configuration

Edit `config.py` to change:
- `CLASS_FOLDERS` — which folders map to which labels
- `BASE_IMAGE_PATH` / `PROJECT_FOLDER` — where data and checkpoints live
- `MODEL_ID_CLIP` / `MODEL_ID_QWEN` — which base models to use

## Performance note

Qwen2.5-1.5B is fairly heavy. **Inference** works fine on a Mac; **training** is
slow on CPU/MPS and may run out of RAM. For real training, push this repo to
GitHub and run it on Colab/a GPU machine — the same code works unchanged there.
