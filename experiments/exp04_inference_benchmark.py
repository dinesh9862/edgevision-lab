
"""
EXP-04: Computational Complexity and Inference Efficiency

Usage:
    python -m experiments.exp04_inference_benchmark --config configs/exp04.yaml

Measures:
    - Parameters
    - MACs and estimated FLOPs
    - CPU batch-one inference latency
    - GPU batch-one inference latency
    - CPU process memory during inference
    - GPU allocated and reserved memory
    - Checkpoint and state-dictionary size
    - Batch-one throughput

All latency measurements use FP32 inference.
"""

import argparse
import json
import platform
import random
import statistics
import threading
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
import torch
import yaml
from thop import profile

from src.classification import create_classification_model


# ============================================================
# 1. Reproducibility
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# 2. Configuration
# ============================================================

def load_config(config_path):
    path = Path(config_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Configuration not found: {path}"
        )

    with open(path, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    required = [
        "experiment",
        "benchmark",
        "models",
        "results",
    ]

    for section in required:
        if section not in config:
            raise KeyError(
                f"Missing configuration section: {section}"
            )

    if not config["models"]:
        raise ValueError("No models configured.")

    return config


# ============================================================
# 3. Environment information
# ============================================================

def collect_environment(config):
    environment = {
        "experiment_id": config["experiment"]["id"],
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python_version": platform.python_version(),
        "pytorch_version": torch.__version__,
        "torchvision_version": None,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "cpu_threads": torch.get_num_threads(),
        "benchmark_batch_size": config["benchmark"]["batch_size"],
        "warmup_iterations": config["benchmark"]["warmup_iterations"],
        "measured_iterations": config["benchmark"]["measured_iterations"],
        "precision": "FP32",
    }

    try:
        import torchvision
        environment["torchvision_version"] = torchvision.__version__
    except Exception:
        pass

    if torch.cuda.is_available():
        environment["gpu_name"] = torch.cuda.get_device_name(0)
        environment["gpu_total_memory_gb"] = round(
            torch.cuda.get_device_properties(0).total_memory
            / (1024 ** 3),
            3,
        )
    else:
        environment["gpu_name"] = None
        environment["gpu_total_memory_gb"] = None

    return environment


# ============================================================
# 4. Model and checkpoint loading
# ============================================================

def load_trained_model(model_config, device):
    model_name = model_config["name"]
    input_size = model_config["input_size"]
    checkpoint_path = Path(model_config["checkpoint"])

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    model = create_classification_model(
        model_name=model_name,
        device=device,
        num_classes=10,
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    if "model_state_dict" not in checkpoint:
        raise KeyError(
            f"model_state_dict missing in {checkpoint_path}"
        )

    if checkpoint.get("model_name") != model_name:
        raise ValueError(
            f"Checkpoint model mismatch: "
            f"{checkpoint.get('model_name')} != {model_name}"
        )

    checkpoint_input_size = checkpoint.get("input_size")

    if checkpoint_input_size is not None:
        if checkpoint_input_size != input_size:
            raise ValueError(
                f"Checkpoint resolution mismatch: "
                f"{checkpoint_input_size} != {input_size}"
            )
        else:
            print(
                f"WARNING: Checkpoint does not contain input_size metadata. "
                f"Using configured input size: {input_size}x{input_size}"
            )

    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    return model, checkpoint


# ============================================================
# 5. Model complexity
# ============================================================

def calculate_model_complexity(model, input_size):
    """
    THOP reports MACs.

    We use the convention:
        FLOPs = 2 * MACs

    This is an estimate based on multiply-add operations.
    """

    model = model.to("cpu")
    model.eval()

    dummy_input = torch.randn(
        1, 3, input_size, input_size
    )

    with torch.no_grad():
        macs, thop_parameters = profile(
            model,
            inputs=(dummy_input,),
            verbose=False,
        )

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    return {
        "total_parameters": int(total_parameters),
        "trainable_parameters": int(trainable_parameters),
        "thop_parameters": int(thop_parameters),
        "macs": float(macs),
        "macs_g": float(macs / 1e9),
        "flops": float(2 * macs),
        "flops_g": float((2 * macs) / 1e9),
    }


# ============================================================
# 6. Model storage size
# ============================================================

def calculate_model_size(model, checkpoint_path):
    checkpoint_bytes = Path(checkpoint_path).stat().st_size

    state_dict_bytes = sum(
        tensor.numel() * tensor.element_size()
        for tensor in model.state_dict().values()
    )

    return {
        "checkpoint_size_bytes": int(checkpoint_bytes),
        "checkpoint_size_mb": checkpoint_bytes / (1024 ** 2),
        "state_dict_size_bytes": int(state_dict_bytes),
        "state_dict_size_mb": state_dict_bytes / (1024 ** 2),
    }


# ============================================================
# 7. CPU memory sampler
# ============================================================

class ProcessMemorySampler:
    """
    Samples current process RSS while inference is running.

    RSS includes the Python process and loaded libraries, not
    just the neural-network model.
    """

    def __init__(self, interval=0.005):
        self.interval = interval
        self.process = psutil.Process()
        self.peak_mb = 0.0
        self.running = False
        self.thread = None

    def sample(self):
        while self.running:
            try:
                memory_mb = (
                    self.process.memory_info().rss
                    / (1024 ** 2)
                )
                self.peak_mb = max(self.peak_mb, memory_mb)
            except psutil.Error:
                pass

            time.sleep(self.interval)

    def start(self):
        self.peak_mb = (
            self.process.memory_info().rss
            / (1024 ** 2)
        )

        self.running = True
        self.thread = threading.Thread(
            target=self.sample,
            daemon=True,
        )
        self.thread.start()

    def stop(self):
        self.running = False

        if self.thread is not None:
            self.thread.join()

        return self.peak_mb


# ============================================================
# 8. CPU inference benchmark
# ============================================================

@torch.inference_mode()
def benchmark_cpu(
    model,
    input_size,
    warmup_iterations,
    measured_iterations,
):
    model = model.to("cpu")
    model.eval()

    dummy_input = torch.randn(
        1, 3, input_size, input_size,
        device="cpu",
    )

    # Warm-up
    for _ in range(warmup_iterations):
        model(dummy_input)

    sampler = ProcessMemorySampler()

    process = psutil.Process()
    baseline_memory_mb = (
        process.memory_info().rss / (1024 ** 2)
    )

    latencies_ms = []

    sampler.start()

    for _ in range(measured_iterations):
        start = time.perf_counter()

        model(dummy_input)

        elapsed = time.perf_counter() - start
        latencies_ms.append(elapsed * 1000)

    peak_memory_mb = sampler.stop()

    median_latency = statistics.median(latencies_ms)

    return {
        "device": "CPU",
        "mean_latency_ms": statistics.mean(latencies_ms),
        "median_latency_ms": median_latency,
        "std_latency_ms": statistics.stdev(latencies_ms),
        "p95_latency_ms": float(np.percentile(latencies_ms, 95)),
        "min_latency_ms": min(latencies_ms),
        "max_latency_ms": max(latencies_ms),
        "throughput_images_per_second": 1000 / median_latency,
        "cpu_baseline_rss_mb": baseline_memory_mb,
        "cpu_peak_rss_mb": peak_memory_mb,
        "cpu_peak_rss_increase_mb": max(
            0.0, peak_memory_mb - baseline_memory_mb
        ),
    }


# ============================================================
# 9. GPU inference benchmark
# ============================================================

@torch.inference_mode()
def benchmark_gpu(
    model,
    input_size,
    warmup_iterations,
    measured_iterations,
):
    if not torch.cuda.is_available():
        return None

    model = model.to("cuda")
    model.eval()

    dummy_input = torch.randn(
        1, 3, input_size, input_size,
        device="cuda",
    )

    # Warm-up
    for _ in range(warmup_iterations):
        model(dummy_input)

    torch.cuda.synchronize()

    # Baseline memory includes the model and input.
    baseline_allocated_mb = (
        torch.cuda.memory_allocated() / (1024 ** 2)
    )

    torch.cuda.reset_peak_memory_stats()

    start_events = []
    end_events = []

    for _ in range(measured_iterations):
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)

        start_event.record()
        model(dummy_input)
        end_event.record()

        start_events.append(start_event)
        end_events.append(end_event)

    torch.cuda.synchronize()

    latencies_ms = [
        start.elapsed_time(end)
        for start, end in zip(start_events, end_events)
    ]

    peak_allocated_mb = (
        torch.cuda.max_memory_allocated() / (1024 ** 2)
    )

    peak_reserved_mb = (
        torch.cuda.max_memory_reserved() / (1024 ** 2)
    )

    median_latency = statistics.median(latencies_ms)

    return {
        "device": "GPU",
        "mean_latency_ms": statistics.mean(latencies_ms),
        "median_latency_ms": median_latency,
        "std_latency_ms": statistics.stdev(latencies_ms),
        "p95_latency_ms": float(np.percentile(latencies_ms, 95)),
        "min_latency_ms": min(latencies_ms),
        "max_latency_ms": max(latencies_ms),
        "throughput_images_per_second": 1000 / median_latency,
        "gpu_baseline_allocated_mb": baseline_allocated_mb,
        "gpu_peak_allocated_mb": peak_allocated_mb,
        "gpu_peak_allocated_increase_mb": max(
            0.0, peak_allocated_mb - baseline_allocated_mb
        ),
        "gpu_peak_reserved_mb": peak_reserved_mb,
    }


# ============================================================
# 10. Plot generation
# ============================================================

def save_plots(results_df, plots_dir):
    plots_dir.mkdir(parents=True, exist_ok=True)

    results_df["configuration"] = (
        results_df["model"]
        + " "
        + results_df["input_size"].astype(str)
        + "x"
        + results_df["input_size"].astype(str)
    )

    # --------------------------------------------------------
    # CPU vs GPU latency
    # --------------------------------------------------------

    pivot = results_df.pivot(
        index="configuration",
        columns="device",
        values="median_latency_ms",
    )

    ax = pivot.plot(
        kind="bar",
        figsize=(12, 6),
    )

    ax.set_ylabel("Median latency (ms)")
    ax.set_xlabel("Model configuration")
    ax.set_title("EXP-04: CPU vs GPU Batch-One Inference Latency")
    ax.grid(axis="y", alpha=0.3)

    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(plots_dir / "latency_comparison.png", dpi=300)
    plt.close()

    # --------------------------------------------------------
    # MACs
    # --------------------------------------------------------

    unique_results = results_df.drop_duplicates(
        subset=["model", "input_size"]
    )

    plt.figure(figsize=(12, 6))

    plt.bar(
        unique_results["configuration"],
        unique_results["macs_g"],
    )

    plt.ylabel("MACs (G)")
    plt.xlabel("Model configuration")
    plt.title("EXP-04: Computational Complexity")
    plt.xticks(rotation=30, ha="right")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(plots_dir / "complexity_comparison.png", dpi=300)
    plt.close()

    # --------------------------------------------------------
    # Memory comparison
    # --------------------------------------------------------

    gpu_results = results_df[
        results_df["device"] == "GPU"
    ]

    if not gpu_results.empty:
        plt.figure(figsize=(12, 6))

        plt.bar(
            gpu_results["configuration"],
            gpu_results["gpu_peak_allocated_mb"],
        )

        plt.ylabel("Peak allocated GPU memory (MB)")
        plt.xlabel("Model configuration")
        plt.title("EXP-04: GPU Memory Consumption")
        plt.xticks(rotation=30, ha="right")
        plt.grid(axis="y", alpha=0.3)
        plt.tight_layout()

        plt.savefig(plots_dir / "memory_comparison.png", dpi=300)
        plt.close()

    # --------------------------------------------------------
    # Accuracy vs latency
    # --------------------------------------------------------

    gpu_results = results_df[
        results_df["device"] == "GPU"
    ]

    if not gpu_results.empty:
        plt.figure(figsize=(9, 6))

        for model_name, group in gpu_results.groupby("model"):
            plt.scatter(
                group["median_latency_ms"],
                group["test_accuracy"],
                label=model_name,
                s=80,
            )

            for _, row in group.iterrows():
                plt.annotate(
                    f'{int(row["input_size"])}x{int(row["input_size"])}',
                    (
                        row["median_latency_ms"],
                        row["test_accuracy"],
                    ),
                )

        plt.xlabel("GPU median latency (ms)")
        plt.ylabel("Test accuracy (%)")
        plt.title("EXP-04: Accuracy vs GPU Inference Latency")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()

        plt.savefig(
            plots_dir / "accuracy_latency_tradeoff.png",
            dpi=300,
        )
        plt.close()


# ============================================================
# 11. Main experiment
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="EXP-04 Inference Efficiency Benchmark"
    )

    parser.add_argument(
        "--config",
        required=True,
        help="Path to EXP-04 YAML configuration",
    )

    args = parser.parse_args()

    config = load_config(args.config)

    benchmark_config = config["benchmark"]
    results_config = config["results"]

    seed = benchmark_config["random_seed"]
    set_seed(seed)

    # Set CPU threads before benchmarking.
    torch.set_num_threads(
        benchmark_config["cpu_threads"]
    )

    warmup = benchmark_config["warmup_iterations"]
    iterations = benchmark_config["measured_iterations"]

    metrics_dir = Path(results_config["metrics_directory"])
    plots_dir = Path(results_config["plots_directory"])
    logs_dir = Path(results_config["logs_directory"])

    for directory in [metrics_dir, plots_dir, logs_dir]:
        directory.mkdir(parents=True, exist_ok=True)

    environment = collect_environment(config)

    with open(
        metrics_dir / "environment.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(environment, file, indent=4)

    print("\n" + "=" * 70)
    print("EXP-04: INFERENCE EFFICIENCY BENCHMARK")
    print("=" * 70)

    print("GPU available:", torch.cuda.is_available())

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    print("CPU threads:", torch.get_num_threads())
    print("Warm-up iterations:", warmup)
    print("Measured iterations:", iterations)
    print("Precision: FP32")

    all_results = []

    for index, model_config in enumerate(config["models"], start=1):
        model_name = model_config["name"]
        input_size = model_config["input_size"]
        checkpoint_path = model_config["checkpoint"]

        print("\n" + "-" * 70)
        print(
            f"[{index}/{len(config['models'])}] "
            f"{model_name} | {input_size}x{input_size}"
        )
        print("-" * 70)

        # Load trained model on CPU.
        model, checkpoint = load_trained_model(
            model_config,
            torch.device("cpu"),
        )

        # Complexity profiling.
        complexity = calculate_model_complexity(
            model,
            input_size,
        )

        # Checkpoint and state-dict size.
        size_metrics = calculate_model_size(
            model,
            checkpoint_path,
        )

        common_result = {
            "experiment_id": config["experiment"]["id"],
            "model": model_name,
            "input_size": input_size,
            "source_experiment": model_config["source_experiment"],
            "best_epoch": checkpoint.get("epoch"),
            "best_validation_accuracy": checkpoint.get(
                "validation_accuracy"
            ),
            "test_accuracy": model_config["test_accuracy"],
            "checkpoint_path": checkpoint_path,
            **complexity,
            **size_metrics,
        }

        print("Parameters:", complexity["total_parameters"])
        print("MACs (G):", round(complexity["macs_g"], 4))
        print("FLOPs (G):", round(complexity["flops_g"], 4))
        print("Checkpoint size (MB):", round(
            size_metrics["checkpoint_size_mb"], 3
        ))

        # CPU benchmark.
        print("\nRunning CPU benchmark...")

        cpu_metrics = benchmark_cpu(
            model=model,
            input_size=input_size,
            warmup_iterations=warmup,
            measured_iterations=iterations,
        )

        cpu_result = {
            **common_result,
            **cpu_metrics,
        }

        all_results.append(cpu_result)

        print(
            "CPU median latency:",
            round(cpu_metrics["median_latency_ms"], 4),
            "ms",
        )

        # GPU benchmark.
        if torch.cuda.is_available():
            print("\nRunning GPU benchmark...")

            model = model.to("cuda")

            gpu_metrics = benchmark_gpu(
                model=model,
                input_size=input_size,
                warmup_iterations=warmup,
                measured_iterations=iterations,
            )

            gpu_result = {
                **common_result,
                **gpu_metrics,
            }

            all_results.append(gpu_result)

            print(
                "GPU median latency:",
                round(gpu_metrics["median_latency_ms"], 4),
                "ms",
            )

            del gpu_metrics

            model = model.to("cpu")
            del model
            torch.cuda.empty_cache()

        else:
            print("CUDA unavailable; GPU benchmark skipped.")

        del cpu_metrics
        if "model" in locals():
            del model

        if "checkpoint" in locals():
            del checkpoint

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # --------------------------------------------------------
    # Save results
    # --------------------------------------------------------

    results_df = pd.DataFrame(all_results)

    csv_path = metrics_dir / "benchmark_results.csv"
    json_path = metrics_dir / "benchmark_results.json"

    results_df.to_csv(csv_path, index=False)

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(
            all_results,
            file,
            indent=4,
        )

    # --------------------------------------------------------
    # Generate plots
    # --------------------------------------------------------

    save_plots(
        results_df,
        plots_dir,
    )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("EXP-04 BENCHMARK COMPLETED")
    print("=" * 70)

    summary_columns = [
        "model",
        "input_size",
        "device",
        "macs_g",
        "median_latency_ms",
        "p95_latency_ms",
        "throughput_images_per_second",
    ]

    print(
        results_df[summary_columns].to_string(index=False)
    )

    print("\nCSV:", csv_path.resolve())
    print("JSON:", json_path.resolve())
    print("Environment:", (metrics_dir / "environment.json").resolve())
    print("Plots:", plots_dir.resolve())


if __name__ == "__main__":
    main()
