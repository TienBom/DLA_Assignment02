import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import Config
from datasets import SegmentationDataset
from losses import CombinedLoss
from metrics import compute_segmentation_metrics
from models import DeepLabV3Plus, UNet
from transforms import get_train_transforms, get_val_transforms
from utils import ensure_dirs, plot_training_history, seed_everything


def build_model(cfg: Config):
    if cfg.model_name == "unet":
        return UNet(num_classes=cfg.num_classes)
    if cfg.model_name == "deeplabv3plus":
        return DeepLabV3Plus(
            num_classes=cfg.num_classes,
            backbone=cfg.deeplab_backbone,
            pretrained_backbone=cfg.pretrained_backbone,
        )
    raise ValueError(f"Unsupported model: {cfg.model_name}")


def train_one_epoch(model, loader, optimizer, criterion, device, scaler=None):
    model.train()
    running_loss = 0.0

    for images, masks, _ in tqdm(loader, desc="Train", leave=False):
        images = images.to(device)
        masks = masks.to(device)
        optimizer.zero_grad(set_to_none=True)

        if scaler is not None:
            with torch.cuda.amp.autocast():
                logits = model(images)
                loss = criterion(logits, masks)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(images)
            loss = criterion(logits, masks)
            loss.backward()
            optimizer.step()

        running_loss += loss.item() * images.size(0)

    return running_loss / len(loader.dataset)


@torch.no_grad()
def validate(model, loader, criterion, device, num_classes, ignore_index=255):
    model.eval()
    running_loss = 0.0
    total_hist = {"pixel_acc": [], "miou": [], "mdice": []}

    for images, masks, _ in tqdm(loader, desc="Val", leave=False):
        images = images.to(device)
        masks = masks.to(device)
        logits = model(images)
        loss = criterion(logits, masks)
        running_loss += loss.item() * images.size(0)

        metrics = compute_segmentation_metrics(logits, masks, num_classes, ignore_index)
        total_hist["pixel_acc"].append(metrics["pixel_acc"])
        total_hist["miou"].append(metrics["miou"])
        total_hist["mdice"].append(metrics["mdice"])

    val_loss = running_loss / len(loader.dataset)
    return {
        "val_loss": val_loss,
        "pixel_acc": sum(total_hist["pixel_acc"]) / len(total_hist["pixel_acc"]),
        "miou": sum(total_hist["miou"]) / len(total_hist["miou"]),
        "mdice": sum(total_hist["mdice"]) / len(total_hist["mdice"]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="unet", choices=["unet", "deeplabv3plus"])
    parser.add_argument("--data_dir", type=str, default="data/camvid")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_classes", type=int, default=12)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--img_size", type=int, default=256)
    args = parser.parse_args()

    cfg = Config(
        data_dir=args.data_dir,
        model_name=args.model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        num_classes=args.num_classes,
        lr=args.lr,
        image_size=(args.img_size, args.img_size),
        device="cuda" if torch.cuda.is_available() else "cpu",
        use_amp=torch.cuda.is_available(),
    )

    seed_everything(cfg.seed)
    ensure_dirs(cfg.checkpoint_dir(), cfg.plot_dir(), cfg.prediction_dir())

    train_ds = SegmentationDataset(
        image_dir=str(Path(cfg.data_dir) / cfg.train_images),
        mask_dir=str(Path(cfg.data_dir) / cfg.train_masks),
        transforms=get_train_transforms(cfg.image_size),
    )
    val_ds = SegmentationDataset(
        image_dir=str(Path(cfg.data_dir) / cfg.val_images),
        mask_dir=str(Path(cfg.data_dir) / cfg.val_masks),
        transforms=get_val_transforms(cfg.image_size),
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=True,
        drop_last=True
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
    )

    model = build_model(cfg).to(cfg.device)
    criterion = CombinedLoss(ignore_index=cfg.ignore_index)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3
    )
    scaler = torch.cuda.amp.GradScaler() if cfg.use_amp else None

    best_miou = -1.0
    history = {"train_loss": [], "val_loss": [], "val_miou": []}
    checkpoint_path = cfg.checkpoint_dir() / f"best_{cfg.model_name}.pth"

    for epoch in range(1, cfg.epochs + 1):
        print(f"\nEpoch [{epoch}/{cfg.epochs}]")
        train_loss = train_one_epoch(
            model, train_loader, optimizer, criterion, cfg.device, scaler
        )
        val_stats = validate(
            model, val_loader, criterion, cfg.device, cfg.num_classes, cfg.ignore_index
        )
        scheduler.step(val_stats["miou"])

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_stats["val_loss"])
        history["val_miou"].append(val_stats["miou"])

        print(
            f"train_loss={train_loss:.4f} | "
            f"val_loss={val_stats['val_loss']:.4f} | "
            f"pixel_acc={val_stats['pixel_acc']:.4f} | "
            f"mIoU={val_stats['miou']:.4f} | "
            f"mDice={val_stats['mdice']:.4f}"
        )

        if val_stats["miou"] > best_miou:
            best_miou = val_stats["miou"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": cfg.__dict__,
                    "best_miou": best_miou,
                },
                checkpoint_path,
            )
            print(f"Saved best checkpoint to: {checkpoint_path}")

    plot_training_history(history, str(cfg.plot_dir() / f"history_{cfg.model_name}.png"))
    with open(cfg.plot_dir() / f"history_{cfg.model_name}.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    print("Training finished.")


if __name__ == "__main__":
    main()
