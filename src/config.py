from dataclasses import dataclass
from pathlib import Path


@dataclass
class Config:
    data_dir: str = "data/camvid"
    output_dir: str = "outputs"
    image_size: tuple = (256, 256)
    num_classes: int = 12
    batch_size: int = 2
    num_workers: int = 0
    epochs: int = 10
    lr: float = 1e-3
    weight_decay: float = 1e-4
    device: str = "cuda"
    model_name: str = "unet"  # unet | deeplabv3plus
    encoder_name: str = "resnet34"  # for unet
    deeplab_backbone: str = "resnet50"
    pretrained_backbone: bool = True
    use_amp: bool = True
    save_best_only: bool = True
    seed: int = 42
    ignore_index: int = 255
    train_images: str = "train/images"
    train_masks: str = "train/masks"
    val_images: str = "val/images"
    val_masks: str = "val/masks"
    test_images: str = "test/images"
    test_masks: str = "test/masks"

    def checkpoint_dir(self) -> Path:
        return Path(self.output_dir) / "checkpoints"

    def prediction_dir(self) -> Path:
        return Path(self.output_dir) / "predictions"

    def plot_dir(self) -> Path:
        return Path(self.output_dir) / "plots"
