
import sys
import copy
from pathlib import Path
from collections import Counter

import yaml
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from experiments.exp05_quantization import (
    MODEL_BUILDERS,
    get_test_loader,
    get_calibration_loader,
)

from src.quantization import (
    load_fp32_model,
    quantize_static_int8,
)


def inspect_quantized_model(static_model, model_name):

    # --------------------------------------------------
    # 1. MODULE TYPE DISTRIBUTION
    # --------------------------------------------------

    print("\n" + "=" * 65)
    print("MODULE TYPE DISTRIBUTION")
    print("=" * 65)

    module_types = Counter(
        type(module).__module__ + "." + type(module).__name__
        for _, module in static_model.named_modules()
    )

    for module_type, count in sorted(module_types.items()):
        print(f"{module_type}: {count}")

    print(
        "\nTotal modules:",
        sum(module_types.values()),
    )

    # --------------------------------------------------
    # 2. IMPORTANT LAYER INSPECTION
    # --------------------------------------------------

    print("\n" + "=" * 65)
    print("IMPORTANT LAYER INSPECTION")
    print("=" * 65)

    if model_name == "mobilenet_v3_large":

        important_layers = [
            "features.0.0",
            "features.0.2",
            "features.4.block.2.fc1",
            "features.4.block.2.fc2",
            "features.4.block.3.0",
            "classifier.3",
        ]

    else:

        important_layers = [
            "features.0.0",
            "features.1.block.1.fc1",
            "features.1.block.1.fc2",
            "features.1.block.2.0",
            "classifier.3",
        ]

    for layer_name in important_layers:

        print("\n" + "-" * 65)
        print("Layer:", layer_name)

        try:

            module = static_model.get_submodule(layer_name)

            print(
                "Module type:",
                type(module).__module__ + "." + type(module).__name__,
            )

            print("Representation:", module)

            weight = getattr(module, "weight", None)

            # Quantized modules can expose weight as a method.
            if callable(weight):
                weight = weight()

            if isinstance(weight, torch.Tensor):

                print("Weight dtype:", weight.dtype)
                print("Weight shape:", tuple(weight.shape))
                print("Is quantized:", weight.is_quantized)

                if weight.is_quantized:

                    qscheme = weight.qscheme()

                    print("Quantization scheme:", qscheme)

                    if qscheme in (
                        torch.per_tensor_affine,
                        torch.per_tensor_symmetric,
                    ):

                        print("Weight scale:", weight.q_scale())
                        print(
                            "Weight zero point:",
                            weight.q_zero_point(),
                        )

                    elif qscheme in (
                        torch.per_channel_affine,
                        torch.per_channel_symmetric,
                        torch.per_channel_affine_float_qparams,
                    ):

                        scales = weight.q_per_channel_scales()
                        zero_points = weight.q_per_channel_zero_points()

                        print(
                            "Per-channel scale count:",
                            scales.numel(),
                        )

                        print(
                            "Per-channel scales (first 10):",
                            scales[:10].tolist(),
                        )

                        print(
                            "Per-channel zero points (first 10):",
                            zero_points[:10].tolist(),
                        )

                else:

                    print("Weight is not quantized.")

            else:

                print("No directly accessible tensor weight.")

        except Exception as error:

            print("Inspection error:", repr(error))

    # --------------------------------------------------
    # 3. INPUT QUANTIZATION PARAMETERS
    # --------------------------------------------------

    print("\n" + "=" * 65)
    print("INPUT QUANTIZATION PARAMETERS")
    print("=" * 65)

    found_parameters = False

    # FX GraphModule may store these as attributes rather
    # than named buffers.

    for name in dir(static_model):

        if (
            "input_scale" in name
            or "input_zero_point" in name
        ):

            try:

                value = getattr(static_model, name)

                if isinstance(value, torch.Tensor):
                    value = value.detach().cpu().tolist()

                print(name, "=", value)
                found_parameters = True

            except Exception as error:

                print(name, "inspection error:", repr(error))

    if not found_parameters:
        print("No input scale/zero-point attributes found by name.")

    # --------------------------------------------------
    # 4. QUANTIZED OPERATORS IN GRAPH
    # --------------------------------------------------

    print("\n" + "=" * 65)
    print("QUANTIZATION OPERATORS")
    print("=" * 65)

    for node in static_model.graph.nodes:

        target = str(node.target).lower()

        if (
            "quantize" in target
            or "dequantize" in target
            or "quantized" in target
        ):

            print(
                "Operation:",
                node.op,
                "| Target:",
                node.target,
            )



def compare_se_weights(fp32_model, static_model, model_name):

    print("\n" + "=" * 65)
    print("FP32 vs INT8 SE WEIGHT COMPARISON")
    print("=" * 65)

    if model_name == "mobilenet_v3_large":

        se_layers = [
            "features.4.block.2.fc1",
            "features.4.block.2.fc2",
        ]

    else:

        se_layers = [
            "features.1.block.1.fc1",
            "features.1.block.1.fc2",
        ]

    for layer_name in se_layers:

        print("\n" + "-" * 65)
        print("Layer:", layer_name)

        fp32_layer = fp32_model.get_submodule(layer_name)
        int8_layer = static_model.get_submodule(layer_name)

        # Original FP32 weights
        fp32_weights = (
            fp32_layer.weight.detach().cpu()
        )

        # Quantized INT8 weights
        int8_weights = int8_layer.weight()

        int8_dequantized = (
            int8_weights.dequantize().cpu()
        )

        print("\nFP32 WEIGHTS")

        print("Shape:", tuple(fp32_weights.shape))
        print("Dtype:", fp32_weights.dtype)
        print("Minimum:", fp32_weights.min().item())
        print("Maximum:", fp32_weights.max().item())
        print("Mean:", fp32_weights.mean().item())
        print("Standard deviation:", fp32_weights.std().item())
        print("Maximum absolute value:", fp32_weights.abs().max().item())

        print("\nINT8 WEIGHTS")

        print("Dtype:", int8_weights.dtype)
        print("Quantization scheme:", int8_weights.qscheme())

        print(
            "Quantized integer minimum:",
            int8_weights.int_repr().min().item(),
        )

        print(
            "Quantized integer maximum:",
            int8_weights.int_repr().max().item(),
        )

        print(
            "Number of zero quantized weights:",
            (int8_weights.int_repr() == 0).sum().item(),
        )

        total_weights = int8_weights.numel()

        zero_percentage = (
            (int8_weights.int_repr() == 0).sum().item()
            / total_weights
        ) * 100

        print(
            f"Zero quantized weights: {zero_percentage:.2f}%"
        )

        print("\nWEIGHT RECONSTRUCTION ERROR")

        difference = (
            fp32_weights - int8_dequantized
        ).abs()

        print(
            "Mean absolute error:",
            difference.mean().item(),
        )

        print(
            "Maximum absolute error:",
            difference.max().item(),
        )

        print(
            "FP32 mean absolute weight:",
            fp32_weights.abs().mean().item(),
        )

        print(
            "INT8 dequantized mean absolute weight:",
            int8_dequantized.abs().mean().item(),
        )

        # Per-channel quantization scales
        if int8_weights.qscheme() in (
            torch.per_channel_affine,
            torch.per_channel_symmetric,
        ):

            scales = int8_weights.q_per_channel_scales()

            print("\nPER-CHANNEL SCALE RANGE")

            print("Minimum scale:", scales.min().item())
            print("Maximum scale:", scales.max().item())


def compare_fp32_and_int8(
    fp32_model,
    static_model,
    test_loader,
    diagnostic_samples=1024,
):

    fp32_outputs = []
    int8_outputs = []
    all_labels = []

    processed = 0

    # --------------------------------------------------
    # SAME IMAGES THROUGH BOTH MODELS
    # --------------------------------------------------

    with torch.inference_mode():

        for images, labels in test_loader:

            remaining = diagnostic_samples - processed

            if remaining <= 0:
                break

            images = images[:remaining].cpu()
            labels = labels[:remaining].cpu()

            output_fp32 = fp32_model(images)
            output_int8 = static_model(images)

            fp32_outputs.append(output_fp32)
            int8_outputs.append(output_int8)
            all_labels.append(labels)

            processed += images.size(0)

    if processed == 0:
        raise RuntimeError("No test images were processed.")

    fp32_outputs = torch.cat(fp32_outputs)
    int8_outputs = torch.cat(int8_outputs)
    labels = torch.cat(all_labels)

    # --------------------------------------------------
    # NUMERICAL COMPARISON
    # --------------------------------------------------

    fp32_predictions = fp32_outputs.argmax(dim=1)
    int8_predictions = int8_outputs.argmax(dim=1)

    agreement = (
        fp32_predictions == int8_predictions
    ).float().mean().item() * 100

    fp32_accuracy = (
        fp32_predictions == labels
    ).float().mean().item() * 100

    int8_accuracy = (
        int8_predictions == labels
    ).float().mean().item() * 100

    absolute_difference = (
        fp32_outputs - int8_outputs
    ).abs()

    # --------------------------------------------------
    # PRINT RESULTS
    # --------------------------------------------------

    print("\n" + "=" * 65)
    print("OUTPUT INFORMATION")
    print("=" * 65)

    print("FP32 output dtype:", fp32_outputs.dtype)
    print("INT8 model output dtype:", int8_outputs.dtype)

    print("FP32 output shape:", fp32_outputs.shape)
    print("INT8 output shape:", int8_outputs.shape)

    print(
        "FP32 outputs finite:",
        torch.isfinite(fp32_outputs).all().item(),
    )

    print(
        "INT8 outputs finite:",
        torch.isfinite(int8_outputs).all().item(),
    )

    print("\n" + "=" * 65)
    print("ACCURACY COMPARISON")
    print("=" * 65)

    print("Images evaluated:", processed)

    print(f"FP32 accuracy: {fp32_accuracy:.2f}%")
    print(f"INT8 accuracy: {int8_accuracy:.2f}%")

    print(f"Prediction agreement: {agreement:.2f}%")

    print("\n" + "=" * 65)
    print("LOGIT DIFFERENCE")
    print("=" * 65)

    print(
        "Mean absolute difference:",
        absolute_difference.mean().item(),
    )

    print(
        "Maximum absolute difference:",
        absolute_difference.max().item(),
    )

    print(
        "FP32 mean absolute logit:",
        fp32_outputs.abs().mean().item(),
    )

    print(
        "INT8 mean absolute logit:",
        int8_outputs.abs().mean().item(),
    )


def main():

    # --------------------------------------------------
    # LOAD CONFIGURATION
    # --------------------------------------------------

    config_path = PROJECT_ROOT / "configs" / "exp05.yaml"

    with open(config_path, "r") as file:
        config = yaml.safe_load(file)

    dataset_config = config["dataset"]
    quant_config = config["quantization"]
    benchmark_config = config["benchmark"]

    torch.set_num_threads(
        benchmark_config["cpu_threads"]
    )

    torch.backends.quantized.engine = (
        quant_config["backend"]
    )

    print("=" * 65)
    print("EXP-05 STATIC INT8 NUMERICAL DIAGNOSTIC")
    print("=" * 65)

    print("Quantization backend:", quant_config["backend"])
    print("CPU threads:", benchmark_config["cpu_threads"])

    # --------------------------------------------------
    # TEST BOTH MODELS
    # --------------------------------------------------

    for model_config in config["models"]:

        model_name = model_config["name"]
        input_size = model_config["input_size"]

        checkpoint_path = (
            PROJECT_ROOT / model_config["checkpoint"]
        )

        print("\n" + "=" * 65)
        print("MODEL:", model_name)
        print("INPUT SIZE:", input_size)
        print("=" * 65)

        # --------------------------------------------------
        # LOAD TRAINED FP32 MODEL
        # --------------------------------------------------

        fp32_model, checkpoint = load_fp32_model(
            MODEL_BUILDERS[model_name],
            str(checkpoint_path),
        )

        fp32_model.eval()

        # --------------------------------------------------
        # PREPARE CALIBRATION DATA
        # --------------------------------------------------

        calibration_loader = get_calibration_loader(
            str(PROJECT_ROOT / dataset_config["root"]),
            input_size,
            quant_config["calibration_batch_size"],
            dataset_config["seed"],
            dataset_config["validation_split"],
            quant_config["calibration_samples"],
        )

        # --------------------------------------------------
        # RECREATE STATIC INT8 MODEL
        # --------------------------------------------------

        model_for_quantization = copy.deepcopy(
            fp32_model
        )

        model_for_quantization._exp05_input_size = (
            input_size
        )

        static_model, calibration_count = (
            quantize_static_int8(
                model_for_quantization,
                calibration_loader,
                quant_config["calibration_samples"],
                quant_config["backend"],
            )
        )

        static_model.eval()

        compare_se_weights(
            fp32_model,
            static_model,
            model_name,
        )

        print("\nCalibration images:", calibration_count)

        # --------------------------------------------------
        # INSPECT STATIC MODEL
        # --------------------------------------------------

        inspect_quantized_model(
            static_model,
            model_name,
        )

        # --------------------------------------------------
        # PREPARE TEST DATA
        # --------------------------------------------------

        test_loader = get_test_loader(
            str(PROJECT_ROOT / dataset_config["root"]),
            input_size,
            batch_size=64,
        )

        # --------------------------------------------------
        # NUMERICAL COMPARISON
        # --------------------------------------------------

        compare_fp32_and_int8(
            fp32_model,
            static_model,
            test_loader,
            diagnostic_samples=1024,
        )

        # --------------------------------------------------
        # RELEASE MODEL REFERENCES
        # --------------------------------------------------

        del fp32_model
        del static_model
        del model_for_quantization
        del calibration_loader
        del test_loader

    print("\n" + "=" * 65)
    print("DIAGNOSTIC COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
