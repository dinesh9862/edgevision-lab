
import copy

import torch
import torch.nn as nn

from torch.ao.quantization import (
    get_default_qconfig_mapping,
    quantize_dynamic,
)
from torch.ao.quantization.quantize_fx import (
    prepare_fx,
    convert_fx,
)



def load_fp32_model(model_builder, checkpoint_path):
    """
    Construct the original FP32 architecture with 10 classes
    and load the trained CIFAR-10 checkpoint.
    """

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    # Reconstruct the CIFAR-10 architecture.
    model = model_builder(
        weights=None,
        num_classes=10,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model.eval()

    return model, checkpoint


def quantize_dynamic_int8(model):
    """
    Apply dynamic INT8 quantization to supported Linear layers.

    Note:
    This does not automatically quantize all convolution layers.
    """

    model_copy = copy.deepcopy(model).cpu().eval()

    quantized_model = quantize_dynamic(
        model_copy,
        {nn.Linear},
        dtype=torch.qint8,
    )

    quantized_model.eval()

    return quantized_model


def quantize_static_int8(
    model,
    calibration_loader,
    calibration_samples,
    backend="x86",
):
    """
    Apply FX graph-mode post-training static quantization.

    Calibration uses representative training images.
    """

    if backend not in torch.backends.quantized.supported_engines:
        raise ValueError(
            f"Unsupported quantization backend: {backend}"
        )

    torch.backends.quantized.engine = backend

    model_copy = copy.deepcopy(model).cpu().eval()

    example_inputs = (
        torch.randn(1, 3, 160, 160),
    )

    # Use the actual input resolution from the calibration data.
    # The caller sets this attribute before invoking this function.
    input_size = model_copy._exp05_input_size

    example_inputs = (
        torch.randn(1, 3, input_size, input_size),
    )

    qconfig_mapping = get_default_qconfig_mapping(backend)

    prepared_model = prepare_fx(
        model_copy,
        qconfig_mapping,
        example_inputs,
    )

    # Calibration: collect activation statistics.
    calibrated_images = 0

    with torch.inference_mode():

        for images, _ in calibration_loader:

            remaining = calibration_samples - calibrated_images

            if remaining <= 0:
                break

            images = images[:remaining].cpu()

            prepared_model(images)

            calibrated_images += images.size(0)

    if calibrated_images == 0:
        raise RuntimeError("No calibration images were processed.")

    # Convert prepared model to quantized model.
    quantized_model = convert_fx(prepared_model)

    quantized_model.eval()

    return quantized_model, calibrated_images
