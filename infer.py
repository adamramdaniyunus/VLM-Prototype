"""Inference: predict the class of a single image or a whole folder."""

import os

import torch

import config
from model import vision_encoder


def test_projector(image_path, models, verbose=True):
    """Predict the class of a single image. `models` = output of load_models()."""
    clip_processor = models["clip_processor"]
    clip_model = models["clip_model"]
    qwen_tokenizer = models["qwen_tokenizer"]
    qwen_model = models["qwen_model"]
    projector = models["projector"]

    projector.eval()
    qwen_model.eval()

    with torch.no_grad():
        visual_embeds = (
            vision_encoder(image_path, clip_processor, clip_model, projector)
            .unsqueeze(1)
            .to(qwen_model.device, dtype=config.MODEL_DTYPE)
        )

    # MUST MATCH TRAINING
    prompt = "Class:"
    text_inputs = qwen_tokenizer(
        prompt, return_tensors="pt", add_special_tokens=False
    ).to(qwen_model.device)
    text_embeds = qwen_model.get_input_embeddings()(text_inputs.input_ids)

    combined_embeds = torch.cat([visual_embeds, text_embeds], dim=1)
    attention_mask = torch.ones(combined_embeds.shape[:2], device=qwen_model.device)

    with torch.no_grad():
        output_ids = qwen_model.generate(
            inputs_embeds=combined_embeds,
            attention_mask=attention_mask,
            max_new_tokens=2,  # 1-2 tokens is enough
            do_sample=False,
            pad_token_id=qwen_tokenizer.eos_token_id,
        )

    result = qwen_tokenizer.decode(output_ids[0], skip_special_tokens=True)
    if verbose:
        print("RAW:", repr(result))
    return result


def _clean(text):
    """Normalize a prediction/label to its first word, lowercased."""
    return text.strip().lower().split()[0] if text.strip() else ""


def test_folder(folder, models):
    """Predict every image under `folder`, recursively.

    If images live in per-class subfolders (e.g. test/cat/1.jpg), the subfolder
    name is treated as the ground-truth label and accuracy is reported.
    """
    results = []
    correct = 0
    total = 0

    for root, _dirs, files in os.walk(folder):
        images = sorted(f for f in files if f.lower().endswith(config.IMAGE_EXTENSIONS))
        if not images:
            continue

        # The immediate parent folder name is the (assumed) true label
        true_label = os.path.basename(root)

        for filename in images:
            path = os.path.join(root, filename)
            pred = test_projector(path, models, verbose=False)

            rel = os.path.relpath(path, folder)
            is_correct = _clean(pred) == _clean(true_label)
            mark = "OK " if is_correct else "  X"
            print(f"[{mark}] {rel:40s} -> {pred!r}")

            results.append({"image": rel, "prediction": pred, "true": true_label})
            total += 1
            correct += int(is_correct)

    print("-" * 60)
    if total:
        acc = 100.0 * correct / total
        print(f"Total: {total} images | Correct: {correct} | Accuracy: {acc:.1f}%")
    else:
        print(f"No images found under: {folder}")
    return results
