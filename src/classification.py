
import torch.nn as nn

from src.model_registry import load_model


def create_classification_model(model_name, device, num_classes=10):
    """
    Load an ImageNet-pretrained model and replace
    its final classification layer for CIFAR-10.
    """

    model = load_model(model_name, device)

    if model_name in {
        "mobilenet_v2",
        "mobilenet_v3_large",
        "mobilenet_v3_small",
    }:
        in_features = model.classifier[-1].in_features

        model.classifier[-1] = nn.Linear(
            in_features,
            num_classes,
        )

    elif model_name == "resnet18":
        in_features = model.fc.in_features

        model.fc = nn.Linear(
            in_features,
            num_classes,
        )

    else:
        raise ValueError(f"Unsupported model: {model_name}")

    return model.to(device)
