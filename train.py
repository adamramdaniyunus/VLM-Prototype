"""Training: retrain the projector layer."""

import os
import torch
import torch.optim as optim
from tqdm.auto import tqdm

import config
from model import vision_encoder


def save_trained_projector(projector, custom_path=None):
    """Save the projector weights."""
    target = custom_path if custom_path else config.PROJECTOR_PATH
    os.makedirs(os.path.dirname(target), exist_ok=True)
    torch.save(projector.state_dict(), target)
    print(f"Model saved to: {target}")


def retrain_projector(train_data, models, epochs=5, lr=1e-5):
    """Train the projector layer on new data. `models` = output of load_models()."""
    clip_processor = models["clip_processor"]
    clip_model = models["clip_model"]
    qwen_tokenizer = models["qwen_tokenizer"]
    qwen_model = models["qwen_model"]
    projector = models["projector"]

    clip_model.eval()
    qwen_model.eval()
    projector.train()

    optimizer = optim.AdamW(projector.parameters(), lr=lr)

    print(f"Starting re-training with {len(train_data)} samples...")
    for epoch in range(epochs):
        total_loss = 0
        pbar = tqdm(train_data, desc=f"Epoch {epoch + 1}/{epochs}")
        for item in pbar:
            img_path = os.path.join(config.BASE_IMAGE_PATH, item["image"])
            if not os.path.exists(img_path):
                continue

            optimizer.zero_grad()

            # Forward
            visual_embeds = (
                vision_encoder(img_path, clip_processor, clip_model, projector)
                .unsqueeze(1)
                .to(qwen_model.device, dtype=config.MODEL_DTYPE)
            )
            q_tokens = qwen_tokenizer(
                "Class:", return_tensors="pt", add_special_tokens=False
            ).to(qwen_model.device)
            a_tokens = qwen_tokenizer(
                item["answer"], return_tensors="pt", add_special_tokens=False
            ).to(qwen_model.device)

            inputs_embeds = torch.cat(
                [
                    visual_embeds,
                    qwen_model.get_input_embeddings()(q_tokens.input_ids),
                    qwen_model.get_input_embeddings()(a_tokens.input_ids),
                ],
                dim=1,
            )

            labels = torch.cat(
                [
                    torch.full((1, 1), -100, device=qwen_model.device),
                    torch.full(q_tokens.input_ids.shape, -100, device=qwen_model.device),
                    a_tokens.input_ids,
                ],
                dim=1,
            )

            outputs = qwen_model(inputs_embeds=inputs_embeds, labels=labels)
            loss = outputs.loss

            # Backward
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

    save_trained_projector(projector)
    return "Training complete"
