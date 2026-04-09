import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt

from datasets import SegmentationDataset
from models import DeepLabV3Plus, UNet
from transforms import get_val_transforms

def build_model(model_name: str, num_classes: int):
    if model_name == "unet":
        return UNet(num_classes=num_classes)
    if model_name == "deeplabv3plus":
        return DeepLabV3Plus(num_classes=num_classes)
    raise ValueError(model_name)

def save_comparison_viz(image, gt, pred1, pred2, m1_name, m2_name, save_path):
    """Hàm tạo ảnh so sánh 4 khung hình: Gốc, Ground Truth, Model 1, Model 2"""
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    
    # Chuyển tensor ảnh về dạng numpy để hiển thị (C, H, W) -> (H, W, C)
    img_np = image.permute(1, 2, 0).numpy()
    # Normalize lại ảnh nếu cần (tùy vào transform của bạn, thường là Mean/Std)
    img_np = (img_np - img_np.min()) / (img_np.max() - img_np.min())

    axes[0].imshow(img_np)
    axes[0].set_title("Original Image")
    
    axes[1].imshow(gt)
    axes[1].set_title("Ground Truth")
    
    axes[2].imshow(pred1)
    axes[2].set_title(f"Pred: {m1_name}")
    
    axes[3].imshow(pred2)
    axes[3].set_title(f"Pred: {m2_name}")

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="data/camvid")
    parser.add_argument("--num_classes", type=int, default=12)
    parser.add_argument("--img_size", type=int, default=256)
    parser.add_argument("--save_dir", type=str, default="outputs/comparison_viz")
    
    # Model 1
    parser.add_argument("--m1_type", type=str, default="unet")
    parser.add_argument("--m1_ckpt", type=str, required=True)
    # Model 2
    parser.add_argument("--m2_type", type=str, default="deeplabv3plus")
    parser.add_argument("--m2_ckpt", type=str, required=True)
    
    args = parser.parse_args()

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load Model 1
    model1 = build_model(args.m1_type, args.num_classes).to(device)
    model1.load_state_dict(torch.load(args.m1_ckpt, map_location=device)["model_state_dict"])
    model1.eval()

    # Load Model 2
    model2 = build_model(args.m2_type, args.num_classes).to(device)
    model2.load_state_dict(torch.load(args.m2_ckpt, map_location=device)["model_state_dict"])
    model2.eval()

    ds = SegmentationDataset(
        image_dir=str(Path(args.data_dir) / "test/images"),
        mask_dir=str(Path(args.data_dir) / "test/masks"),
        transforms=get_val_transforms((args.img_size, args.img_size)),
    )
    loader = DataLoader(ds, batch_size=1, shuffle=False)

    for images, masks, names in tqdm(loader, desc="Comparing Models"):
        images = images.to(device)
        
        # Inference Model 1
        out1 = model1(images)
        pred1 = torch.argmax(out1, dim=1).squeeze(0).cpu().numpy()
        
        # Inference Model 2
        out2 = model2(images)
        pred2 = torch.argmax(out2, dim=1).squeeze(0).cpu().numpy()
        
        gt = masks.squeeze(0).cpu().numpy()
        img_raw = images.squeeze(0).cpu()

        # Lưu ảnh so sánh
        save_path = save_dir / f"{Path(names[0]).stem}_compare.png"
        save_comparison_viz(img_raw, gt, pred1, pred2, args.m1_type, args.m2_type, str(save_path))

    print(f"Visual comparison saved to: {save_dir}")

if __name__ == "__main__":
    main()