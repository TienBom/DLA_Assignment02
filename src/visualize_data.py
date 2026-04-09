import random
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_MASK_DIR = BASE_DIR / "data/raw/camvid_raw"
PROCESSED_MASK_DIR = BASE_DIR / "data/camvid/train/masks"
IMAGE_DIR = BASE_DIR / "data/camvid/train/images"

COLORMAP = np.array([
    [128, 128, 128],
    [128, 0, 0],
    [192, 192, 128],
    [128, 64, 128],
    [0, 0, 192],
    [128, 128, 0],
    [192, 128, 128],
    [64, 64, 128],
    [64, 0, 128],
    [64, 64, 0],
    [0, 128, 192],
    [0, 0, 0],
], dtype=np.uint8)


def mask_to_color(mask):
    mask = np.clip(mask, 0, len(COLORMAP) - 1)
    return COLORMAP[mask]


def get_random_sample():
    image_paths = list(IMAGE_DIR.glob("*.png")) + list(IMAGE_DIR.glob("*.jpg")) + list(IMAGE_DIR.glob("*.jpeg"))

    if not image_paths:
        raise FileNotFoundError(f"Không tìm thấy ảnh trong: {IMAGE_DIR}")

    img_path = random.choice(image_paths)
    name = img_path.name
    processed_mask_path = PROCESSED_MASK_DIR / name

    if not processed_mask_path.exists():
        raise FileNotFoundError(f"Không tìm thấy processed mask: {processed_mask_path}")

    raw_mask_path = None
    if RAW_MASK_DIR.exists():
        matches = list(RAW_MASK_DIR.rglob(name))
        if matches:
            raw_mask_path = matches[0]

    return img_path, raw_mask_path, processed_mask_path


def visualize(n_samples=3, save_path=None):
    print(f"IMAGE_DIR = {IMAGE_DIR}")
    print(f"RAW_MASK_DIR = {RAW_MASK_DIR}")
    print(f"PROCESSED_MASK_DIR = {PROCESSED_MASK_DIR}")

    plt.figure(figsize=(12, 4 * n_samples))

    for i in range(n_samples):
        img_path, raw_mask_path, proc_mask_path = get_random_sample()

        print(f"[{i+1}] image = {img_path.name}")
        print(f"    raw_mask = {raw_mask_path}")
        print(f"    proc_mask = {proc_mask_path}")

        image = cv2.imread(str(img_path))
        if image is None:
            raise ValueError(f"Không đọc được ảnh: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if raw_mask_path and raw_mask_path.exists():
            raw_mask = cv2.imread(str(raw_mask_path))
            raw_mask = cv2.cvtColor(raw_mask, cv2.COLOR_BGR2RGB)
        else:
            raw_mask = np.zeros_like(image)

        proc_mask = cv2.imread(str(proc_mask_path), cv2.IMREAD_GRAYSCALE)
        if proc_mask is None:
            raise ValueError(f"Không đọc được processed mask: {proc_mask_path}")

        proc_mask_color = mask_to_color(proc_mask)

        plt.subplot(n_samples, 3, i * 3 + 1)
        plt.imshow(image)
        plt.title("Image")
        plt.axis("off")

        # plt.subplot(n_samples, 3, i * 3 + 2)
        # plt.imshow(raw_mask)
        # plt.title("Raw Mask")
        # plt.axis("off")

        plt.subplot(n_samples, 3, i * 3 + 3)
        plt.imshow(proc_mask_color)
        plt.title("Converted Mask")
        plt.axis("off")

    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Đã lưu ảnh tại: {save_path}")
    else:
        plt.show()


if __name__ == "__main__":
    visualize(n_samples=3, save_path=None)