
import torchvision.models as models


MODEL_REGISTRY = {

    "mobilenet_v2": {
        "builder": models.mobilenet_v2,
        "weights": models.MobileNet_V2_Weights.DEFAULT
    },

    "mobilenet_v3_large": {
        "builder": models.mobilenet_v3_large,
        "weights": models.MobileNet_V3_Large_Weights.DEFAULT
    },

    "mobilenet_v3_small": {
        "builder": models.mobilenet_v3_small,
        "weights": models.MobileNet_V3_Small_Weights.DEFAULT
    },

    "resnet18": {
        "builder": models.resnet18,
        "weights": models.ResNet18_Weights.DEFAULT
    }

}


def load_model(model_name, device):

    if model_name not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model: {model_name}"
        )

    config = MODEL_REGISTRY[model_name]

    model = config["builder"](
        weights=config["weights"]
    )

    model = model.to(device)

    model.eval()

    return model
