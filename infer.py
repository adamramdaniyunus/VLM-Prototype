"""Inference: predict the class of a single image."""

import torch

import config
from model import vision_encoder


def test_projector(image_path, models):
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
    print("RAW:", repr(result))
    return result
