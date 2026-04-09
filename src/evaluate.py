import argparse
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np

from datasets import SegmentationDataset
from metrics import compute_segmentation_metrics
from models import DeepLabV3Plus, UNet
from transforms import get_val_transforms

def build_model(model_name: str, num_classes: int):
    if model_name == "unet":
        return UNet(num_classes=num_classes)
    if model_name == "deeplabv3plus":
        return DeepLabV3Plus(num_classes=num_classes)
    raise ValueError(model_name)

@torch.no_grad()
def evaluate_model(model_name, checkpoint_path, loader, device, num_classes):
    """Hàm đánh giá một model cụ thể và trả về kết quả trung bình"""
    print(f"\nEvaluating {model_name}...")
    model = build_model(model_name, num_classes).to(device)
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    scores = {"pixel_acc": [], "miou": [], "mdice": []}
    
    for images, masks, _ in tqdm(loader, desc=f"Testing {model_name}"):
        images, masks = images.to(device), masks.to(device)
        logits = model(images)
        m = compute_segmentation_metrics(logits, masks, num_classes)
        
        scores["pixel_acc"].append(m["pixel_acc"])
        scores["miou"].append(m["miou"])
        scores["mdice"].append(m["mdice"])

    # Tính trung bình
    avg_results = {k: sum(v) / len(v) for k, v in scores.items()}
    return avg_results

def save_comparison_chart(all_results, save_path):
    """Vẽ và lưu biểu đồ so sánh các model"""
    models = list(all_results.keys())
    metrics = list(all_results[models[0]].keys())
    
    x = np.arange(len(metrics))  # Vị trí các nhóm metric
    width = 0.35  # Độ rộng cột
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    for i, model_name in enumerate(models):
        values = [all_results[model_name][m] for m in metrics]
        offset = (i - (len(models)-1)/2) * width
        rects = ax.bar(x + offset, values, width, label=model_name)
        ax.bar_label(rects, padding=3, fmt='%.4f')

    ax.set_ylabel('Scores')
    ax.set_title('Model Performance Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels([m.upper() for m in metrics])
    ax.legend()
    ax.grid(axis='y', linestyle='--', alpha=0.7)

    plt.tight_layout()
    plt.savefig(save_path)
    print(f"\nComparison chart saved to: {save_path}")

def main():
    # Giả sử bạn muốn so sánh nhanh, có thể cấu hình danh sách model ở đây
    # Hoặc sửa argparse để nhận list strings
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="data/camvid")
    parser.add_argument("--num_classes", type=int, default=12)
    parser.add_argument("--img_size", type=int, default=256)
    parser.add_argument("--output_chart", type=str, default="comparison_results.png")
    
    # Cấu hình 2 model để so sánh
    # Model 1
    parser.add_argument("--m1_type", type=str, required=True, choices=["unet", "deeplabv3plus"])
    parser.add_argument("--m1_ckpt", type=str, required=True)
    # Model 2
    parser.add_argument("--m2_type", type=str, required=True, choices=["unet", "deeplabv3plus"])
    parser.add_argument("--m2_ckpt", type=str, required=True)
    
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Chuẩn bị Data Loader chung
    ds = SegmentationDataset(
        image_dir=str(Path(args.data_dir) / "test/images"),
        mask_dir=str(Path(args.data_dir) / "test/masks"),
        transforms=get_val_transforms((args.img_size, args.img_size)),
    )
    loader = DataLoader(ds, batch_size=4, shuffle=False)

    # Dictionary lưu kết quả tổng hợp
    all_comparison_results = {}

    # Đánh giá Model 1
    all_comparison_results[f"{args.m1_type}_v1"] = evaluate_model(
        args.m1_type, args.m1_ckpt, loader, device, args.num_classes
    )

    # Đánh giá Model 2
    all_comparison_results[f"{args.m2_type}_v2"] = evaluate_model(
        args.m2_type, args.m2_ckpt, loader, device, args.num_classes
    )

    # In kết quả dạng bảng text
    # In tiêu đề bảng (Header)
    print("\n" + "="*60)
    print(f"{'Metric':<15} | {args.m1_type:<20} | {args.m2_type:<20}")
    print("-" * 60)
    
    # Vòng lặp để in từng dòng kết quả
    for metric_name in ["pixel_acc", "miou", "mdice"]:
        val1 = all_comparison_results[f"{args.m1_type}_v1"][metric_name]
        val2 = all_comparison_results[f"{args.m2_type}_v2"][metric_name]
        
        # Sửa lỗi UnboundLocalError và ValueError định dạng tại đây
        print(f"{metric_name.upper():<15} | {val1:<20.4f} | {val2:<20.4f}")
    
    print("="*60)

    # Vẽ và lưu biểu đồ
    save_comparison_chart(all_comparison_results, args.output_chart)

if __name__ == "__main__":
    main()