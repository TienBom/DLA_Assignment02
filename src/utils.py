import os
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

CAMVID_COLORMAP = np.array(
    [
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
    ],
    dtype=np.uint8,
)


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def ensure_dirs(*paths):
    for path in paths:
        Path(path).mkdir(parents=True, exist_ok=True)


def denormalize_image(image_tensor: torch.Tensor) -> np.ndarray:
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    image = image_tensor.detach().cpu().permute(1, 2, 0).numpy()
    image = (image * std + mean) * 255.0
    return np.clip(image, 0, 255).astype(np.uint8)


def mask_to_color(mask: np.ndarray, colormap: np.ndarray = CAMVID_COLORMAP) -> np.ndarray:
    mask = np.clip(mask, 0, len(colormap) - 1)
    return colormap[mask]


def save_visualization(image_tensor, gt_mask, pred_mask, save_path: str):
    image = denormalize_image(image_tensor)
    gt_color = mask_to_color(gt_mask)
    pred_color = mask_to_color(pred_mask)

    fig = plt.figure(figsize=(12, 4))
    ax1 = fig.add_subplot(1, 3, 1)
    ax2 = fig.add_subplot(1, 3, 2)
    ax3 = fig.add_subplot(1, 3, 3)

    ax1.imshow(image)
    ax1.set_title("Image")
    ax1.axis("off")

    ax2.imshow(gt_color)
    ax2.set_title("Ground Truth")
    ax2.axis("off")

    ax3.imshow(pred_color)
    ax3.set_title("Prediction")
    ax3.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_training_history(history: dict, save_path: str):
    epochs = list(range(1, len(history["train_loss"]) + 1))
    fig = plt.figure(figsize=(8, 5))
    ax = fig.add_subplot(1, 1, 1)
    ax.plot(epochs, history["train_loss"], label="train_loss")
    ax.plot(epochs, history["val_loss"], label="val_loss")
    ax.plot(epochs, history["val_miou"], label="val_mIoU")
    ax.set_xlabel("Epoch")
    ax.legend()
    ax.set_title("Training History")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
