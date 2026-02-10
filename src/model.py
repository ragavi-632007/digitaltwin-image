import torch.nn as nn
from torchvision import models

def build_emotion_model(num_classes=7):
    """
    ResNet18-based emotion recognition model
    adapted for FER-2013
    """

    model = models.resnet18(
        weights=models.ResNet18_Weights.IMAGENET1K_V1
    )

    # Freeze early layers
    for name, param in model.named_parameters():
        if "layer4" not in name:
            param.requires_grad = False

    # Replace classifier head
    model.fc = nn.Sequential(
        nn.Linear(512, 256),
        nn.BatchNorm1d(256),
        nn.ReLU(inplace=True),
        nn.Dropout(0.4),
        nn.Linear(256, num_classes)
    )

    return model
