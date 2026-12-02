"""Sorts APTOS 2019 images into data/train/<grade>/ folders.
  python prepare_data.py --csv train.csv --images train_images --out data/train
"""
import argparse
import csv
import os
import shutil


def main():
    parser = argparse.ArgumentParser(description="Sort APTOS images into grade folders.")
    parser.add_argument("--csv", required=True, help="APTOS train.csv (columns: id_code, diagnosis)")
    parser.add_argument("--images", required=True, help="Folder with the .png images")
    parser.add_argument("--out", default="data/train")
    args = parser.parse_args()

    copied = missing = 0
    with open(args.csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            src = os.path.join(args.images, row["id_code"] + ".png")
            if not os.path.exists(src):
                missing += 1
                continue
            dst = os.path.join(args.out, str(row["diagnosis"]))
            os.makedirs(dst, exist_ok=True)
            shutil.copy(src, dst)
            copied += 1
    print(f"Copied {copied} images. Missing: {missing}.")


if __name__ == "__main__":
    main()
