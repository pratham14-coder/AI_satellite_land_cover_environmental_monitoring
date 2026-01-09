import torch.nn as nn
from torchvision.models import efficientnet_b0

def get_model(num_classes):
    model = efficientnet_b0(pretrained = True)

    for param in model.parameters():
        param.requires_grad = False

    for param in model.features[-2:].parameters():
        param.requires_grad = True

    model.classifier[1] = nn.Linear(
        model.classifier[1].in_features,
        num_classes
    )

    return model
