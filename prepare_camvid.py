import os
import urllib.request
import zipfile
from pathlib import Path
import shutil
import cv2
import numpy as np
from tqdm import tqdm

# =========================
# CONFIG
# =========================
DATA_URL = "https://github.com/alexgkendall/SegNet-Tutorial/archive/refs/heads/master.zip"
DATA_DIR = Path("data")
RAW_DIR = DATA_DIR / "raw"
OUT_DIR = DATA_DIR / "camvid"

# CamVid class color map (11 classes + void)
CAMVID_COLORMAP = {
    (128, 128, 128): 0,  # Sky
    (128, 0, 0): 1,      # Building
    (192, 192, 128): 2,  # Pole
    (128, 64, 128): 3,   # Road
    (0, 0, 192): 4,      # Pavement
    (128, 128, 0): 5,    # Tree
    (192, 128, 128): 6,  # SignSymbol
    (64, 64, 128): 7,    # Fence
    (64, 0, 128): 8,     # Car
    (64, 64, 0): 9,      # Pedestrian
    (0, 128, 192): 10,   # Bicyclist
    (0, 0, 0): 11        # Void
}


# =========================
# DOWNLOAD
# =========================
def download_dataset():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = RAW_DIR / "camvid.zip"

    if zip_path.exists():
        print("Dataset already downloaded.")
        return zip_path

    print("Downloading CamVid dataset...")
    urllib.request.urlretrieve(DATA_URL, zip_path)
    print("Download completed.")
    return zip_path


# =========================
# EXTRACT
# =========================
def extract_dataset(zip_path):
    extract_path = RAW_DIR / "camvid_raw"

    if extract_path.exists():
        print("Dataset already extracted.")
        return extract_path

    print("Extracting dataset...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_path)

    print("Extraction done.")
    return extract_path


# =========================
# COLOR → INDEX MASK
# =========================
def convert_mask(mask_path):
    mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)

    if mask is None:
        raise ValueError(f"Không đọc được mask: {mask_path}")

    # Nếu mask đã là 1 kênh, coi như đã là class index
    if len(mask.shape) == 2:
        return mask.astype(np.uint8)

    # Nếu mask là RGB/BGR thì convert theo colormap
    mask = cv2.cvtColor(mask, cv2.COLOR_BGR2RGB)
    h, w, _ = mask.shape
    label_mask = np.full((h, w), 11, dtype=np.uint8)  # mặc định là void

    for color, idx in CAMVID_COLORMAP.items():
        matches = np.all(mask == color, axis=-1)
        label_mask[matches] = idx

    return label_mask


# =========================
# PROCESS SPLIT
# =========================
def process_split(src_img_dir, src_mask_dir, dst_img_dir, dst_mask_dir):
    dst_img_dir.mkdir(parents=True, exist_ok=True)
    dst_mask_dir.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(list(Path(src_img_dir).glob("*.png")))

    for img_path in tqdm(image_paths, desc=f"Processing {src_img_dir}"):
        name = img_path.name
        mask_path = Path(src_mask_dir) / name

        if not mask_path.exists():
            continue

        # Copy image
        shutil.copy(img_path, dst_img_dir / name)

        # Convert mask
        label_mask = convert_mask(mask_path)
        unique_classes = np.unique(label_mask)
        print(f"{name} -> unique classes: {unique_classes}")
        cv2.imwrite(str(dst_mask_dir / name), label_mask)


# =========================
# MAIN PIPELINE
# =========================
def prepare_camvid():
    zip_path = download_dataset()
    extract_path = extract_dataset(zip_path)

    # Tìm thư mục thực tế
    root = next(extract_path.glob("*"))

    # Dataset path trong repo SegNet
    camvid_root = root / "CamVid"

    print("Preparing dataset...")

    process_split(
        camvid_root / "train",
        camvid_root / "trainannot",
        OUT_DIR / "train/images",
        OUT_DIR / "train/masks"
    )

    process_split(
        camvid_root / "val",
        camvid_root / "valannot",
        OUT_DIR / "val/images",
        OUT_DIR / "val/masks"
    )

    process_split(
        camvid_root / "test",
        camvid_root / "testannot",
        OUT_DIR / "test/images",
        OUT_DIR / "test/masks"
    )

    print("\n✅ CamVid dataset ready!")
    print(f"Saved at: {OUT_DIR}")


if __name__ == "__main__":
    prepare_camvid()