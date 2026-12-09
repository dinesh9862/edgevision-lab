
import platform
import torch
import torchvision


def get_environment_info():

    info = {
        "operating_system": platform.platform(),
        "python_version": platform.python_version(),
        "pytorch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_runtime": torch.version.cuda,
        "cpu": platform.processor(),
        "device": "cpu"
    }

    if torch.cuda.is_available():

        properties = torch.cuda.get_device_properties(0)

        info.update({
            "device": properties.name,
            "gpu_total_memory_gb": round(
                properties.total_memory / (1024 ** 3), 2
            ),
            "cuda_device_count": torch.cuda.device_count(),
            "cudnn_version": torch.backends.cudnn.version()
        })

    return info


def print_environment(info):

    print("\n========== ENVIRONMENT ==========")

    for key, value in info.items():
        print(f"{key}: {value}")

    print("=================================\n")
