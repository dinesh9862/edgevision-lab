
import copy
import csv
import json
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import yaml

from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms

from src.quantization import (
    load_fp32_model,
    quantize_dynamic_int8,
    quantize_static_int8,
)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

CONFIG_PATH = "configs/exp05.yaml"

MODEL_BUILDERS = {
    "mobilenet_v3_large": models.mobilenet_v3_large,
    "mobilenet_v3_small": models.mobilenet_v3_small,
}


# --------------------------------------------------
# DATASET
# --------------------------------------------------

def get_test_loader(data_dir, input_size, batch_size):

    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)

    transform = transforms.Compose([
        transforms.Resize((input_size, input_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    test_dataset = datasets.CIFAR10(
        root=data_dir,
        train=False,
        download=False,
        transform=transform,
    )

    return DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )


def get_calibration_loader(
    data_dir,
    input_size,
    batch_size,
    seed,
    validation_split,
    calibration_samples,
):

    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)

    # Match inference preprocessing, without random augmentation.
    transform = transforms.Compose([
        transforms.Resize((input_size, input_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    train_dataset = datasets.CIFAR10(
        root=data_dir,
        train=True,
        download=False,
        transform=transform,
    )

    generator = torch.Generator().manual_seed(seed)

    indices = torch.randperm(
        len(train_dataset),
        generator=generator,
    ).tolist()

    validation_size = int(
        len(train_dataset) * validation_split
    )

    training_indices = indices[validation_size:]

    # Calibration is restricted to the training partition.
    selected_indices = training_indices[:calibration_samples]

    calibration_dataset = Subset(
        train_dataset,
        selected_indices,
    )

    return DataLoader(
        calibration_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )


# --------------------------------------------------
# EVALUATION
# --------------------------------------------------

def evaluate_model(model, test_loader):

    model.eval()

    criterion = torch.nn.CrossEntropyLoss()

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.inference_mode():

        for images, labels in test_loader:

            images = images.cpu()
            labels = labels.cpu()

            outputs = model(images)

            loss = criterion(outputs, labels)

            batch_size = labels.size(0)

            total_loss += loss.item() * batch_size

            predictions = outputs.argmax(dim=1)

            correct += (
                predictions == labels
            ).sum().item()

            total += batch_size

    return {
        "test_loss": total_loss / total,
        "test_accuracy": 100.0 * correct / total,
        "test_images": total,
    }


# --------------------------------------------------
# CPU LATENCY BENCHMARK
# --------------------------------------------------

def benchmark_cpu(
    model,
    input_size,
    warmup_iterations,
    measured_iterations,
):

    model.eval()
    model.cpu()

    dummy_input = torch.randn(
        1,
        3,
        input_size,
        input_size,
    )

    with torch.inference_mode():

        # Warmup
        for _ in range(warmup_iterations):
            model(dummy_input)

        latencies = []

        # Measurement
        for _ in range(measured_iterations):

            start = time.perf_counter()

            model(dummy_input)

            end = time.perf_counter()

            latencies.append(
                (end - start) * 1000
            )

    latencies = np.array(latencies)

    median_latency = float(np.median(latencies))

    return {
        "latency_mean_ms": float(np.mean(latencies)),
        "latency_median_ms": median_latency,
        "latency_std_ms": float(np.std(latencies)),
        "latency_p95_ms": float(np.percentile(latencies, 95)),
        "latency_min_ms": float(np.min(latencies)),
        "latency_max_ms": float(np.max(latencies)),
        "derived_images_per_second": 1000.0 / median_latency,
    }


# --------------------------------------------------
# MODEL SAVING
# --------------------------------------------------

def save_model_artifacts(model, output_dir, model_name, variant):

    output_dir.mkdir(parents=True, exist_ok=True)

    model_path = output_dir / f"{model_name}_{variant}.pt"

    state_dict_path = (
        output_dir / f"{model_name}_{variant}_state_dict.pth"
    )

    # Save complete model for later loading/inference.
    torch.save(model, model_path)

    # Save weights separately for storage comparison.
    torch.save(model.state_dict(), state_dict_path)

    return {
        "model_file": str(model_path),
        "model_file_size_bytes": model_path.stat().st_size,
        "state_dict_file": str(state_dict_path),
        "state_dict_size_bytes": state_dict_path.stat().st_size,
    }


# --------------------------------------------------
# EXPERIMENT
# --------------------------------------------------

def run_experiment():

    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    experiment_id = config["experiment"]["id"]

    dataset_config = config["dataset"]
    quant_config = config["quantization"]
    benchmark_config = config["benchmark"]
    result_config = config["results"]

    result_dir = Path(result_config["directory"])

    models_dir = result_dir / "models"
    metrics_dir = result_dir / "metrics"
    logs_dir = result_dir / "logs"

    models_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(
        benchmark_config["cpu_threads"]
    )

    torch.backends.quantized.engine = quant_config["backend"]

    print("=" * 65)
    print("EXP-05: POST-TRAINING INT8 QUANTIZATION")
    print("=" * 65)

    print("PyTorch:", torch.__version__)
    print("Quantization backend:", torch.backends.quantized.engine)
    print("CPU threads:", torch.get_num_threads())

    results = []

    for model_config in config["models"]:

        model_name = model_config["name"]
        input_size = model_config["input_size"]
        checkpoint_path = model_config["checkpoint"]

        print("\n" + "=" * 65)
        print("MODEL:", model_name)
        print("INPUT SIZE:", input_size)
        print("=" * 65)

        model_builder = MODEL_BUILDERS[model_name]

        fp32_model, checkpoint = load_fp32_model(
            model_builder,
            checkpoint_path,
        )

        # Validate checkpoint metadata.
        if checkpoint["model_name"] != model_name:
            raise ValueError("Checkpoint model name mismatch.")

        if checkpoint["input_size"] != input_size:
            raise ValueError("Checkpoint input size mismatch.")

        # Prepare test and calibration datasets.
        test_loader = get_test_loader(
            dataset_config["root"],
            input_size,
            batch_size=64,
        )

        calibration_loader = get_calibration_loader(
            dataset_config["root"],
            input_size,
            quant_config["calibration_batch_size"],
            dataset_config["seed"],
            dataset_config["validation_split"],
            quant_config["calibration_samples"],
        )

        checkpoint_size = Path(checkpoint_path).stat().st_size

        variants = {}

        variants["fp32"] = fp32_model

        # Dynamic quantization.
        try:

            variants["dynamic_int8"] = quantize_dynamic_int8(
                fp32_model
            )

        except Exception as error:

            print("Dynamic quantization failed:", error)

            results.append({
                "experiment_id": experiment_id,
                "model": model_name,
                "input_size": input_size,
                "variant": "dynamic_int8",
                "status": "failed",
                "error": str(error),
            })

        # Static quantization.
        try:

            static_model = copy.deepcopy(fp32_model)

            # Supply input resolution to the quantization utility.
            static_model._exp05_input_size = input_size

            static_model, calibration_count = quantize_static_int8(
                static_model,
                calibration_loader,
                quant_config["calibration_samples"],
                quant_config["backend"],
            )

            variants["static_int8"] = static_model

            print("Calibration images:", calibration_count)

        except Exception as error:

            print("Static quantization failed:", error)
            traceback.print_exc()

            results.append({
                "experiment_id": experiment_id,
                "model": model_name,
                "input_size": input_size,
                "variant": "static_int8",
                "status": "failed",
                "error": str(error),
            })

        # Evaluate each successful model variant.
        for variant_name, model in variants.items():

            print("\nEvaluating:", variant_name)

            model.eval()
            model.cpu()

            accuracy_metrics = evaluate_model(
                model,
                test_loader,
            )

            latency_metrics = benchmark_cpu(
                model,
                input_size,
                benchmark_config["warmup_iterations"],
                benchmark_config["measured_iterations"],
            )

            artifact_metrics = save_model_artifacts(
                model,
                models_dir,
                model_name,
                variant_name,
            )

            result = {
                "experiment_id": experiment_id,
                "model": model_name,
                "input_size": input_size,
                "variant": variant_name,
                "status": "success",
                "checkpoint_size_bytes": checkpoint_size,
                "validation_accuracy": checkpoint["validation_accuracy"],
                **accuracy_metrics,
                **latency_metrics,
                **artifact_metrics,
            }

            results.append(result)

            print(
                f"Test accuracy: {accuracy_metrics['test_accuracy']:.2f}%"
            )

            print(
                f"Median CPU latency: "
                f"{latency_metrics['latency_median_ms']:.3f} ms"
            )

            print(
                f"Model artifact: "
                f"{artifact_metrics['model_file_size_bytes'] / 1024**2:.2f} MB"
            )

    # Save JSON.
    json_path = metrics_dir / "quantization_results.json"

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    # Save CSV.
    csv_path = metrics_dir / "quantization_results.csv"

    if results:

        fieldnames = sorted({
            key
            for row in results
            for key in row.keys()
        })

        with open(csv_path, "w", newline="", encoding="utf-8") as file:

            writer = csv.DictWriter(
                file,
                fieldnames=fieldnames,
            )

            writer.writeheader()
            writer.writerows(results)

    print("\n" + "=" * 65)
    print("EXP-05 COMPLETED")
    print("=" * 65)

    print("JSON:", json_path)
    print("CSV:", csv_path)

    print("\nReview failed variants in the result files if any.")


if __name__ == "__main__":
    run_experiment()
