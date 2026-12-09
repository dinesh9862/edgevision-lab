
import os
import json
import torch
import yaml
import pandas as pd

from pathlib import Path

from src.environment import (
    get_environment_info,
    print_environment
)

from src.model_registry import load_model

from src.benchmark import (
    benchmark_model,
    count_parameters
)


# ------------------------------------------------
# 1. PROJECT CONFIGURATION
# ------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

CONFIG_PATH = ROOT / "configs" / "exp01.yaml"

with open(CONFIG_PATH, "r") as file:
    config = yaml.safe_load(file)


# ------------------------------------------------
# 2. DEVICE CONFIGURATION
# ------------------------------------------------

device_name = config["hardware"]["device"]

if device_name == "cuda":

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. Check NVIDIA driver "
            "and CUDA-enabled PyTorch installation."
        )

    device = torch.device("cuda")

else:
    device = torch.device(device_name)


torch.manual_seed(config["benchmark"]["seed"])

if device.type == "cuda":

    torch.cuda.manual_seed_all(
        config["benchmark"]["seed"]
    )

    torch.set_num_threads(
        config["benchmark"]["num_threads"]
    )

    torch.backends.cudnn.benchmark = True


# ------------------------------------------------
# 3. OUTPUT DIRECTORIES
# ------------------------------------------------

output_dir = ROOT / config["results"]["directory"]

metrics_dir = output_dir / "metrics"
architecture_dir = output_dir / "architecture"
environment_dir = output_dir / "environment"

for directory in [
    metrics_dir,
    architecture_dir,
    environment_dir
]:

    directory.mkdir(
        parents=True,
        exist_ok=True
    )


# ------------------------------------------------
# 4. ENVIRONMENT INFORMATION
# ------------------------------------------------

environment = get_environment_info()

print_environment(environment)

with open(
    environment_dir / "environment.json",
    "w"
) as file:

    json.dump(
        environment,
        file,
        indent=4
    )


# ------------------------------------------------
# 5. INPUT GENERATION
# ------------------------------------------------

input_size = config["benchmark"]["input_size"]
batch_size = config["benchmark"]["batch_size"]

input_tensor = torch.rand(
    batch_size,
    3,
    input_size,
    input_size,
    device=device
)

# ImageNet normalization
mean = torch.tensor(
    [0.485, 0.456, 0.406],
    device=device
).view(1, 3, 1, 1)

std = torch.tensor(
    [0.229, 0.224, 0.225],
    device=device
).view(1, 3, 1, 1)

input_tensor = (input_tensor - mean) / std


# ------------------------------------------------
# 6. MODEL EXPERIMENT
# ------------------------------------------------

all_results = []

for model_name in config["models"]:

    print("\n" + "=" * 55)

    print("Experimenting with:", model_name)

    print("=" * 55)

    model = load_model(
        model_name,
        device
    )

    # Record architecture information
    total_params, trainable_params = (
        count_parameters(model)
    )

    architecture_info = []

    for layer_name, module in model.named_modules():

        if layer_name == "":
            continue

        direct_params = sum(
            parameter.numel()
            for parameter in module.parameters(
                recurse=False
            )
        )

        architecture_info.append({
            "layer_name": layer_name,
            "layer_type": module.__class__.__name__,
            "direct_parameters": direct_params
        })

    if config["results"]["save_architecture"]:

        architecture_df = pd.DataFrame(
            architecture_info
        )

        architecture_df.to_csv(
            architecture_dir /
            f"{model_name}_architecture.csv",
            index=False
        )

    # Run benchmark
    metrics = benchmark_model(
        model=model,
        input_tensor=input_tensor,
        warmup_iterations=config["benchmark"][
            "warmup_iterations"
        ],
        benchmark_iterations=config["benchmark"][
            "benchmark_iterations"
        ],
        repeats=config["benchmark"]["repeats"]
    )

    result = {
        "experiment_id": config["experiment"]["id"],
        "model": model_name,
        "input_size": input_size,
        "batch_size": batch_size,
        **metrics
    }

    all_results.append(result)

    print("\nRESULT")

    for key, value in result.items():

        print(f"{key}: {value}")

    # Release model resources
    del model

    if device.type == "cuda":
        torch.cuda.empty_cache()


# ------------------------------------------------
# 7. SAVE RESULTS
# ------------------------------------------------

if config["results"]["save_metrics"]:

    results_df = pd.DataFrame(all_results)

    results_df.to_csv(
        metrics_dir / "exp01_results.csv",
        index=False
    )

    with open(
        metrics_dir / "exp01_results.json",
        "w"
    ) as file:

        json.dump(
            all_results,
            file,
            indent=4
        )


print("\n" + "=" * 55)

print("EXPERIMENT 01 COMPLETED")

print("=" * 55)

print(results_df[
    [
        "model",
        "total_parameters",
        "state_dict_tensor_size_mb",
        "median_latency_ms",
        "peak_gpu_memory_mb"
    ]
].to_string(index=False))

print("\nResults saved to:", output_dir)
