import torch.nn as nn
import segmentation_models_pytorch as smp


class DeepLabV3Plus(nn.Module):
    def __init__(
        self,
        num_classes: int,
        backbone: str = "resnet50",
        pretrained_backbone: bool = True,
    ):
        super().__init__()
        encoder_weights = "imagenet" if pretrained_backbone else None
        self.model = smp.DeepLabV3Plus(
            encoder_name=backbone,
            encoder_weights=encoder_weights,
            in_channels=3,
            classes=num_classes,
            activation=None,
        )

    def forward(self, x):
        return self.model(x)
