"""Train the model.  python train.py --data data/train --epochs 5"""
import argparse

from core.model import MODEL_PATH
from core.train import train


def main():
    parser = argparse.ArgumentParser(description="Train the DR grading model.")
    parser.add_argument("--data", default="data/train", help="Folder with subfolders 0-4")
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()
    train(args.data, epochs=args.epochs)
    print(f"Model saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
