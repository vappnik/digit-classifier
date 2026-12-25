"""
export_dataset.py - I use this script to pack all 60,000 MNIST training images into grayscale
PNG sprite sheets and a small labels JS file for my dataset page.

I run it from the project root with:
    python3 web/export_dataset.py
"""

import json
import math
import os
import numpy as np
import pandas as pd
from PIL import Image

WEB_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(os.path.dirname(WEB_DIR))
CSV_PATH = os.path.join(ROOT_DIR, "data", "mnist_train_60000.csv")
OUT_DIR = os.path.join(WEB_DIR, "dataset")
TRAIN_COUNT = 60000
SHEET_COLS = 100
SHEET_ROWS = 100
PER_SHEET = SHEET_COLS * SHEET_ROWS
TILE = 28


def main():
    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(f"Could not find MNIST CSV at: {CSV_PATH}")

    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"Reading {CSV_PATH} ...")
    data = pd.read_csv(CSV_PATH).to_numpy(dtype=np.uint8)

    # I shuffle all 60,000 MNIST training images with a fixed seed so the order stays repeatable.
    rng = np.random.default_rng(42)
    rng.shuffle(data)
    train_data = data[:TRAIN_COUNT]

    labels = train_data[:, 0]
    pixels = train_data[:, 1:].reshape(-1, TILE, TILE)
    total = len(labels)
    num_sheets = math.ceil(total / PER_SHEET)

    print(f"Packing {total:,} images into {num_sheets} grayscale PNG sprite sheets...")
    total_bytes = 0

    for s in range(num_sheets):
        start = s * PER_SHEET
        end = min(start + PER_SHEET, total)
        chunk = pixels[start:end]
        count = len(chunk)
        rows = math.ceil(count / SHEET_COLS)

        canvas = np.zeros((rows * TILE, SHEET_COLS * TILE), dtype=np.uint8)
        for idx in range(count):
            r = idx // SHEET_COLS
            c = idx % SHEET_COLS
            canvas[r * TILE:(r + 1) * TILE, c * TILE:(c + 1) * TILE] = chunk[idx]

        sheet_path = os.path.join(OUT_DIR, f"mnist_sheet_{s}.png")
        Image.fromarray(canvas, mode="L").save(sheet_path, format="PNG", optimize=True)
        sz = os.path.getsize(sheet_path)
        total_bytes += sz
        print(f"  Saved mnist_sheet_{s}.png ({count:,} digits, {canvas.shape[1]}x{canvas.shape[0]}, {sz / 1024:.1f} KB)")

    # I precompute counts for each digit so the filter badges in my UI load right away.
    digit_counts = [int(np.sum(labels == d)) for d in range(10)]
    meta = {
        "count": total,
        "sheetCols": SHEET_COLS,
        "sheetRows": SHEET_ROWS,
        "perSheet": PER_SHEET,
        "sheets": num_sheets,
        "tileSize": TILE,
        "digitCounts": digit_counts,
        "labels": "".join(str(int(v)) for v in labels),
    }

    labels_path = os.path.join(OUT_DIR, "mnist_labels.js")
    with open(labels_path, "w", encoding="utf-8") as f:
        f.write("// Exported by web/export_dataset.py - 60,000 MNIST training labels.\n")
        f.write("window.MNIST_DATASET_META = ")
        json.dump(meta, f, separators=(",", ":"))
        f.write(";\n")

    lbl_sz = os.path.getsize(labels_path)
    print(f"  Saved mnist_labels.js ({lbl_sz / 1024:.1f} KB)")
    print(f"Done! Total dataset bundle: {(total_bytes + lbl_sz) / (1024 * 1024):.2f} MB")


if __name__ == "__main__":
    main()
