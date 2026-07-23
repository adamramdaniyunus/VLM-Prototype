"""Dataset preparation: scan image folders and balance samples per class."""

import os
import random
from collections import defaultdict

import config


def build_dataset(class_folders=None):
    """Scan image folders and build a list [{"image": ..., "answer": label}, ...].

    `image` is stored as a path relative to BASE_IMAGE_PATH.
    """
    if class_folders is None:
        class_folders = config.CLASS_FOLDERS

    dataset = []
    for folder_rel, label in class_folders.items():
        folder_abs = os.path.join(config.BASE_IMAGE_PATH, folder_rel)

        if not os.path.exists(folder_abs):
            print(f"Warning: folder {folder_abs} not found.")
            continue

        files = [
            f for f in os.listdir(folder_abs)
            if f.lower().endswith(config.IMAGE_EXTENSIONS)
        ]
        for filename in files:
            dataset.append({
                "image": os.path.join(folder_rel, filename),
                "answer": label,
            })

    print(f"Total samples collected: {len(dataset)}")
    return dataset


def balanced_dataset(dataset, per_class=45, seed=42):
    """Take at most `per_class` samples per label to balance them, then shuffle."""
    rng = random.Random(seed)

    by_label = defaultdict(list)
    for item in dataset:
        by_label[item["answer"]].append(item)

    balanced = []
    for label, items in by_label.items():
        n = min(len(items), per_class)
        balanced.extend(rng.sample(items, n))
        print(f"  {label}: {n}/{len(items)} samples used")

    rng.shuffle(balanced)
    print(f"Total balanced samples: {len(balanced)}")
    return balanced
