from pathlib import Path
from typing import Tuple

import cv2
import torch
from torch.utils.data import Dataset


class SegmentationDataset(Dataset):
    def __init__(self, image_dir: str, mask_dir: str, transforms=None):
        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir)
        self.transforms = transforms
        self.image_paths = sorted(
            [
                p
                for p in self.image_dir.iterdir()
                if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
            ]
        )
        if not self.image_paths:
            raise FileNotFoundError(f"No images found in {self.image_dir}")

    def __len__(self) -> int:
        return len(self.image_paths)

    def _find_mask_path(self, image_path: Path) -> Path:
        stem = image_path.stem
        candidates = [
            self.mask_dir / f"{stem}.png",
            self.mask_dir / f"{stem}.jpg",
            self.mask_dir / f"{stem}.bmp",
        ]
        for candidate in candidates:
            if candidate.exists():
                return candidate
        raise FileNotFoundError(f"Mask not found for image: {image_path.name}")

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str]:
        image_path = self.image_paths[idx]
        mask_path = self._find_mask_path(image_path)

        image = cv2.imread(str(image_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

        if mask is None:
            raise ValueError(f"Could not read mask: {mask_path}")

        if self.transforms is not None:
            augmented = self.transforms(image=image, mask=mask)
            image = augmented["image"]
            mask = augmented["mask"]
        else:
            image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
            mask = torch.from_numpy(mask).long()

        return image, mask.long(), image_path.name
