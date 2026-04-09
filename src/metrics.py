import torch


def _fast_hist(
    pred: torch.Tensor,
    target: torch.Tensor,
    num_classes: int,
    ignore_index: int = 255,
):
    mask = target != ignore_index
    pred = pred[mask]
    target = target[mask]
    hist = torch.bincount(
        num_classes * target + pred,
        minlength=num_classes**2,
    ).reshape(num_classes, num_classes)
    return hist


@torch.no_grad()
def compute_segmentation_metrics(
    logits: torch.Tensor,
    target: torch.Tensor,
    num_classes: int,
    ignore_index: int = 255,
):
    pred = torch.argmax(logits, dim=1)
    hist = _fast_hist(pred.flatten(), target.flatten(), num_classes, ignore_index)

    correct = torch.diag(hist).sum().float()
    total = hist.sum().float().clamp(min=1)
    pixel_acc = correct / total

    intersection = torch.diag(hist).float()
    union = hist.sum(1).float() + hist.sum(0).float() - intersection
    iou = intersection / union.clamp(min=1)
    miou = iou.mean()

    dice = (2 * intersection) / (hist.sum(1).float() + hist.sum(0).float()).clamp(min=1)
    mdice = dice.mean()

    return {
        "pixel_acc": pixel_acc.item(),
        "miou": miou.item(),
        "mdice": mdice.item(),
        "class_iou": iou.cpu().tolist(),
    }
