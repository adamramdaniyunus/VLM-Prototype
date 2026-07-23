"""Entry point / CLI for the Vision Encoder.

Example usage:
    python main.py test  --image cat/1.jpg         # predict a single image
    python main.py train --data train_data.json    # retrain the projector
    python main.py load                            # just check the models load
"""

import argparse
import json

from model import load_models


def cmd_load(_args):
    load_models()
    print("Vision Encoder system is ready.")


def cmd_test(args):
    from infer import test_projector, test_folder

    models = load_models()
    if args.dir:
        test_folder(args.dir, models)
    else:
        result = test_projector(args.image, models)
        print("Prediction:", result)


def cmd_train(args):
    from train import retrain_projector

    if args.data:
        # Use a JSON file: [{"image": "...", "answer": "..."}, ...]
        with open(args.data, "r") as f:
            train_data = json.load(f)
    else:
        # Build the dataset directly from folders (config.CLASS_FOLDERS)
        from dataset import build_dataset, balanced_dataset

        train_data = build_dataset()
        if args.balance:
            train_data = balanced_dataset(train_data, per_class=args.per_class)

    models = load_models()
    retrain_projector(train_data, models, epochs=args.epochs, lr=args.lr)


def cmd_build_data(args):
    from dataset import build_dataset, balanced_dataset

    data = build_dataset()
    if args.balance:
        data = balanced_dataset(data, per_class=args.per_class)

    with open(args.out, "w") as f:
        json.dump(data, f, indent=2)
    print(f"Dataset saved to: {args.out} ({len(data)} items)")


def main():
    parser = argparse.ArgumentParser(description="Vision Encoder (CLIP + Qwen + projector)")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("load", help="Load models only (check everything is ready)")

    p_test = sub.add_parser("test", help="Predict the class of an image or a whole folder")
    g_test = p_test.add_mutually_exclusive_group(required=True)
    g_test.add_argument("--image", help="Path to a single image")
    g_test.add_argument("--dir", help="Folder of images (scanned recursively; subfolders = labels)")

    p_train = sub.add_parser("train", help="Retrain the projector")
    p_train.add_argument("--data", default=None,
                         help="Training data JSON file. If omitted, built from CLASS_FOLDERS.")
    p_train.add_argument("--balance", action="store_true", help="Balance the number of samples per class")
    p_train.add_argument("--per-class", type=int, default=45, help="Max samples per class when --balance is set")
    p_train.add_argument("--epochs", type=int, default=5)
    p_train.add_argument("--lr", type=float, default=1e-5)

    p_build = sub.add_parser("build-data", help="Scan folders & save the dataset to JSON")
    p_build.add_argument("--out", default="train_data.json", help="Output JSON file")
    p_build.add_argument("--balance", action="store_true")
    p_build.add_argument("--per-class", type=int, default=45)

    args = parser.parse_args()
    handlers = {
        "load": cmd_load,
        "test": cmd_test,
        "train": cmd_train,
        "build-data": cmd_build_data,
    }
    handlers[args.command](args)


if __name__ == "__main__":
    main()
