
"""
EXP-03: Input Resolution Ablation
---------------------------------
Compare MobileNetV3-Large and MobileNetV3-Small on CIFAR-10
at different input resolutions.

Example:
    python -m experiments.exp03_resolution_ablation --config configs/exp03_128.yaml

    python -m experiments.exp03_resolution_ablation --config configs/exp03_160.yaml
"""

import argparse
import json
import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn as nn
import yaml

from sklearn.metrics import classification_report, confusion_matrix

from src.classification import create_classification_model
from src.dataset import get_cifar10_dataloaders, CIFAR10_CLASSES

from src.training import (
    train_one_epoch,
    evaluate_model,
    save_training_checkpoint,
    load_training_checkpoint,
)


# =========================================================
# 1. Reproducibility
# =========================================================

def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# =========================================================
# 2. Configuration and run metadata
# =========================================================

def load_config(config_path):
    config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {config_path}"
        )

    with open(config_path, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    required_sections = [
        "experiment",
        "dataset",
        "training",
        "hardware",
        "models",
        "results",
    ]

    for section in required_sections:
        if section not in config:
            raise KeyError(
                f"Missing '{section}' section in {config_path}"
            )

    if "input_size" not in config["dataset"]:
        raise KeyError(
            "dataset.input_size is missing from the YAML file."
        )

    if not config["models"]:
        raise ValueError("No models specified in the YAML file.")

    return config


def create_run_metadata(config):
    """
    Settings that must remain unchanged when resuming a run.
    """

    return {
        "experiment_id": config["experiment"]["id"],
        "input_size": config["dataset"]["input_size"],
        "dataset": config["dataset"]["name"],
        "validation_split": config["dataset"]["validation_split"],
        "num_classes": config["dataset"]["num_classes"],
        "models": config["models"],
        "batch_size": config["training"]["batch_size"],
        "epochs": config["training"]["epochs"],
        "learning_rate": config["training"]["learning_rate"],
        "weight_decay": config["training"]["weight_decay"],
        "seed": config["training"]["seed"],
        "num_workers": config["training"]["num_workers"],
    }


def validate_or_save_metadata(metadata, metrics_dir):
    """
    Prevents accidentally mixing different experiment settings
    in the same output directory.
    """

    metadata_path = metrics_dir / "experiment_metadata.json"

    if metadata_path.exists():
        with open(metadata_path, "r", encoding="utf-8") as file:
            previous_metadata = json.load(file)

        if previous_metadata != metadata:
            raise ValueError(
                "\nExperiment settings do not match the existing run.\n"
                f"Existing metadata: {metadata_path}\n"
                "Use a new results directory or restore the original "
                "configuration before continuing."
            )

        print("Existing experiment metadata verified.")

    else:
        with open(metadata_path, "w", encoding="utf-8") as file:
            json.dump(metadata, file, indent=4)

        print("Experiment metadata saved.")


# =========================================================
# 3. Save training history
# =========================================================

def save_history(history, model_name, metrics_dir, all_histories):

    all_histories[model_name] = history

    individual_path = (
        metrics_dir / f"{model_name}_history.csv"
    )

    pd.DataFrame(history).to_csv(
        individual_path,
        index=False,
    )

    combined_history = []

    for model_history in all_histories.values():
        combined_history.extend(model_history)

    if combined_history:
        pd.DataFrame(combined_history).to_csv(
            metrics_dir / "training_history.csv",
            index=False,
        )


# =========================================================
# 4. Save classification results
# =========================================================

def save_results(final_results, metrics_dir):

    json_path = (
        metrics_dir / "classification_results.json"
    )

    csv_path = (
        metrics_dir / "classification_results.csv"
    )

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(final_results, file, indent=4)

    pd.DataFrame(final_results).to_csv(
        csv_path,
        index=False,
    )


# =========================================================
# 5. Load previous results
# =========================================================

def load_previous_results(metrics_dir):

    all_histories = {}
    final_results = []

    history_path = metrics_dir / "training_history.csv"

    if history_path.exists():

        previous_history = pd.read_csv(history_path)

        if not previous_history.empty:
            for model_name, group in previous_history.groupby("model"):
                all_histories[model_name] = (
                    group.to_dict("records")
                )

    results_path = (
        metrics_dir / "classification_results.json"
    )

    if results_path.exists():

        with open(results_path, "r", encoding="utf-8") as file:
            final_results = json.load(file)

    return all_histories, final_results


# =========================================================
# 6. Generate training plots
# =========================================================

def save_plots(all_histories, plots_dir, input_size):

    # Training and validation loss
    plt.figure(figsize=(10, 6))

    for model_name, history in all_histories.items():

        if not history:
            continue

        epochs = [item["epoch"] for item in history]

        train_losses = [
            item["train_loss"] for item in history
        ]

        validation_losses = [
            item["validation_loss"] for item in history
        ]

        plt.plot(
            epochs,
            train_losses,
            label=f"{model_name} - train",
        )

        plt.plot(
            epochs,
            validation_losses,
            linestyle="--",
            label=f"{model_name} - validation",
        )

    plt.xlabel("Epoch")
    plt.ylabel("Cross-Entropy Loss")
    plt.title(
        f"EXP-03: Training and Validation Loss ({input_size}x{input_size})"
    )
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        plots_dir / "training_loss.png",
        dpi=300,
    )

    plt.close()

    # Validation accuracy
    plt.figure(figsize=(10, 6))

    for model_name, history in all_histories.items():

        if not history:
            continue

        epochs = [item["epoch"] for item in history]

        accuracies = [
            item["validation_accuracy"] for item in history
        ]

        plt.plot(
            epochs,
            accuracies,
            marker="o",
            label=model_name,
        )

    plt.xlabel("Epoch")
    plt.ylabel("Validation Accuracy (%)")
    plt.title(
        f"EXP-03: Validation Accuracy ({input_size}x{input_size})"
    )
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        plots_dir / "validation_accuracy.png",
        dpi=300,
    )

    plt.close()


# =========================================================
# 7. Main experiment
# =========================================================

def main():

    # -----------------------------------------------------
    # Read command-line configuration
    # -----------------------------------------------------

    parser = argparse.ArgumentParser(
        description="EXP-03 Input Resolution Ablation"
    )

    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to the experiment YAML configuration",
    )

    args = parser.parse_args()

    config = load_config(args.config)

    experiment_id = config["experiment"]["id"]

    dataset_config = config["dataset"]
    training_config = config["training"]
    hardware_config = config["hardware"]

    input_size = dataset_config["input_size"]
    seed = training_config["seed"]

    if input_size <= 0:
        raise ValueError("Input resolution must be greater than zero.")

    set_seed(seed)

    # -----------------------------------------------------
    # Device and mixed precision
    # -----------------------------------------------------

    requested_device = hardware_config["device"]

    if requested_device == "cuda" and not torch.cuda.is_available():
        print("CUDA is unavailable. Falling back to CPU.")

    device = torch.device(
        requested_device
        if requested_device != "cuda" or torch.cuda.is_available()
        else "cpu"
    )

    use_amp = (
        hardware_config["mixed_precision"]
        and device.type == "cuda"
    )

    print("\n" + "=" * 65)
    print("EXP-03: INPUT RESOLUTION ABLATION")
    print("=" * 65)

    print("Experiment ID:", experiment_id)
    print("Input resolution:", f"{input_size}x{input_size}")
    print("Models:", config["models"])
    print("Device:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
    else:
        print("GPU: Not used")

    print("Mixed precision:", use_amp)

    print("Batch size:", training_config["batch_size"])
    print("Epochs:", training_config["epochs"])
    print("Learning rate:", training_config["learning_rate"])
    print("Seed:", seed)

    # -----------------------------------------------------
    # Create output directories
    # -----------------------------------------------------

    output_dir = Path(config["results"]["directory"])

    checkpoint_dir = output_dir / "checkpoints"
    metrics_dir = output_dir / "metrics"
    plots_dir = output_dir / "plots"
    predictions_dir = output_dir / "predictions"

    for directory in [
        checkpoint_dir,
        metrics_dir,
        plots_dir,
        predictions_dir,
    ]:
        directory.mkdir(parents=True, exist_ok=True)

    # -----------------------------------------------------
    # Validate experiment settings
    # -----------------------------------------------------

    metadata = create_run_metadata(config)

    validate_or_save_metadata(
        metadata,
        metrics_dir,
    )

    # -----------------------------------------------------
    # Load previous metrics
    # -----------------------------------------------------

    all_histories, final_results = load_previous_results(
        metrics_dir
    )

    # -----------------------------------------------------
    # Load CIFAR-10
    # -----------------------------------------------------

    print("\nLoading CIFAR-10 dataset...")

    train_loader, val_loader, test_loader = (
        get_cifar10_dataloaders(
            data_dir=dataset_config["root"],
            batch_size=training_config["batch_size"],
            validation_split=dataset_config["validation_split"],
            num_workers=training_config["num_workers"],
            seed=seed,
            input_size=input_size,
        )
    )

    print("\nDataset loaded successfully.")

    print("Training images:", len(train_loader.dataset))
    print("Validation images:", len(val_loader.dataset))
    print("Test images:", len(test_loader.dataset))

    # Verify actual tensor resolution before training
    sample_images, sample_labels = next(iter(train_loader))

    print("Training batch shape:", tuple(sample_images.shape))
    print("Training label shape:", tuple(sample_labels.shape))

    expected_shape = (3, input_size, input_size)

    if tuple(sample_images.shape[1:]) != expected_shape:
        raise ValueError(
            "Dataset image dimensions do not match the configured "
            f"input size. Expected {expected_shape}, got "
            f"{tuple(sample_images.shape[1:])}"
        )

    del sample_images
    del sample_labels

    # -----------------------------------------------------
    # Training settings
    # -----------------------------------------------------

    criterion = nn.CrossEntropyLoss()

    epochs = training_config["epochs"]
    learning_rate = training_config["learning_rate"]
    weight_decay = training_config["weight_decay"]

    # -----------------------------------------------------
    # Train each model
    # -----------------------------------------------------

    for model_name in config["models"]:

        print("\n" + "=" * 65)
        print("Training model:", model_name)
        print("Input resolution:", f"{input_size}x{input_size}")
        print("=" * 65)

        # Create a fresh ImageNet-pretrained model and replace
        # its classification head for CIFAR-10.
        model = create_classification_model(
            model_name=model_name,
            device=device,
            num_classes=dataset_config["num_classes"],
        )

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )

        scaler = torch.amp.GradScaler(
            "cuda",
            enabled=use_amp,
        )

        # Separate checkpoints for each model and resolution
        best_checkpoint_path = (
            checkpoint_dir / f"{model_name}_best.pth"
        )

        last_checkpoint_path = (
            checkpoint_dir / f"{model_name}_last.pth"
        )

        best_val_accuracy = 0.0
        best_epoch = 0
        history = []
        start_epoch = 1

        # -------------------------------------------------
        # Resume from latest checkpoint
        # -------------------------------------------------

        if last_checkpoint_path.exists():

            print("\nLatest checkpoint found.")

            saved_checkpoint = load_training_checkpoint(
                path=last_checkpoint_path,
                model=model,
                optimizer=optimizer,
                scaler=scaler,
                device=device,
            )

            if saved_checkpoint["experiment_id"] != experiment_id:
                raise ValueError(
                    "Checkpoint experiment ID does not match."
                )

            if saved_checkpoint["model_name"] != model_name:
                raise ValueError(
                    "Checkpoint model name does not match."
                )

            if saved_checkpoint["seed"] != seed:
                raise ValueError(
                    "Checkpoint seed does not match."
                )

            start_epoch = saved_checkpoint["epoch"] + 1
            best_epoch = saved_checkpoint["best_epoch"]
            best_val_accuracy = saved_checkpoint["best_val_accuracy"]
            history = saved_checkpoint["history"]

            print(
                "Resuming after epoch:",
                saved_checkpoint["epoch"],
            )

            print("Next epoch:", start_epoch)

            print(
                "Best validation accuracy:",
                f"{best_val_accuracy:.2f}%",
            )

        else:

            print("\nNo latest checkpoint found.")
            print("Starting from Epoch 1.")

        # -------------------------------------------------
        # Epoch training loop
        # -------------------------------------------------

        for epoch in range(start_epoch, epochs + 1):

            if device.type == "cuda":
                torch.cuda.synchronize()

            start_time = time.perf_counter()

            # Training
            train_loss, train_accuracy = train_one_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
                device,
                scaler,
                use_amp,
            )

            # Validation
            validation = evaluate_model(
                model,
                val_loader,
                criterion,
                device,
                use_amp,
            )

            if device.type == "cuda":
                torch.cuda.synchronize()

            elapsed = time.perf_counter() - start_time

            # Record metrics
            epoch_record = {
                "experiment_id": experiment_id,
                "input_size": input_size,
                "model": model_name,
                "epoch": epoch,
                "train_loss": train_loss,
                "train_accuracy": train_accuracy,
                "validation_loss": validation["loss"],
                "validation_accuracy": validation["accuracy"],
                "epoch_time_seconds": elapsed,
            }

            history.append(epoch_record)

            print(
                f"\nEpoch [{epoch}/{epochs}] "
                f"Train Loss: {train_loss:.4f} "
                f"Train Acc: {train_accuracy:.2f}% "
                f"Val Loss: {validation['loss']:.4f} "
                f"Val Acc: {validation['accuracy']:.2f}% "
                f"Time: {elapsed:.1f}s"
            )

            # ---------------------------------------------
            # Save best validation checkpoint
            # ---------------------------------------------

            if validation["accuracy"] > best_val_accuracy:

                best_val_accuracy = validation["accuracy"]
                best_epoch = epoch

                torch.save(
                    {
                        "experiment_id": experiment_id,
                        "model_name": model_name,
                        "input_size": input_size,
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "validation_accuracy": best_val_accuracy,
                        "seed": seed,
                    },
                    best_checkpoint_path,
                )

                print("New best model saved.")

            # ---------------------------------------------
            # Save latest checkpoint for resuming
            # ---------------------------------------------

            save_training_checkpoint(
                path=last_checkpoint_path,
                model=model,
                optimizer=optimizer,
                scaler=scaler,
                epoch=epoch,
                best_epoch=best_epoch,
                best_val_accuracy=best_val_accuracy,
                history=history,
                experiment_id=experiment_id,
                model_name=model_name,
                seed=seed,
            )

            print("Latest checkpoint saved.")

            # Save CSV history after every epoch
            save_history(
                history,
                model_name,
                metrics_dir,
                all_histories,
            )

            # Update plots after every epoch
            save_plots(
                all_histories,
                plots_dir,
                input_size,
            )

        # -------------------------------------------------
        # Load best checkpoint
        # -------------------------------------------------

        if not best_checkpoint_path.exists():

            raise FileNotFoundError(
                f"Best checkpoint not found: {best_checkpoint_path}"
            )

        best_checkpoint = torch.load(
            best_checkpoint_path,
            map_location=device,
            weights_only=True,
        )

        if best_checkpoint["input_size"] != input_size:
            raise ValueError(
                "Best checkpoint input resolution does not match."
            )

        model.load_state_dict(
            best_checkpoint["model_state_dict"]
        )

        best_epoch = best_checkpoint["epoch"]

        best_val_accuracy = (
            best_checkpoint["validation_accuracy"]
        )

        # -------------------------------------------------
        # Final test evaluation
        # -------------------------------------------------

        print("\nEvaluating best checkpoint on test dataset...")

        test_result = evaluate_model(
            model,
            test_loader,
            criterion,
            device,
            use_amp,
        )

        print("\nBest epoch:", best_epoch)

        print(
            "Best validation accuracy:",
            f"{best_val_accuracy:.2f}%",
        )

        print(
            "Test loss:",
            f"{test_result['loss']:.6f}",
        )

        print(
            "Test accuracy:",
            f"{test_result['accuracy']:.2f}%",
        )

        # -------------------------------------------------
        # Classification report
        # -------------------------------------------------

        report = classification_report(
            test_result["labels"],
            test_result["predictions"],
            labels=list(range(dataset_config["num_classes"])),
            target_names=CIFAR10_CLASSES,
            output_dict=True,
            zero_division=0,
        )

        report_path = (
            predictions_dir / f"{model_name}_report.json"
        )

        with open(report_path, "w", encoding="utf-8") as file:
            json.dump(report, file, indent=4)

        # -------------------------------------------------
        # Confusion matrix
        # -------------------------------------------------

        matrix = confusion_matrix(
            test_result["labels"],
            test_result["predictions"],
            labels=list(range(dataset_config["num_classes"])),
        )

        matrix_path = (
            predictions_dir /
            f"{model_name}_confusion_matrix.csv"
        )

        pd.DataFrame(
            matrix,
            index=CIFAR10_CLASSES,
            columns=CIFAR10_CLASSES,
        ).to_csv(matrix_path)

        # -------------------------------------------------
        # Save final model result
        # -------------------------------------------------

        model_result = {
            "experiment_id": experiment_id,
            "input_size": input_size,
            "model": model_name,
            "best_epoch": best_epoch,
            "best_validation_accuracy": best_val_accuracy,
            "test_loss": test_result["loss"],
            "test_accuracy": test_result["accuracy"],
            "parameters": sum(
                parameter.numel()
                for parameter in model.parameters()
            ),
        }

        # Replace previous result for this model in this run
        final_results = [
            result
            for result in final_results
            if result["model"] != model_name
        ]

        final_results.append(model_result)

        save_results(
            final_results,
            metrics_dir,
        )

        print("\nModel evaluation completed:", model_name)

        # -------------------------------------------------
        # Release GPU memory
        # -------------------------------------------------

        del model
        del optimizer
        del scaler

        if device.type == "cuda":
            torch.cuda.empty_cache()

    # -----------------------------------------------------
    # Final plots and summary
    # -----------------------------------------------------

    save_plots(
        all_histories,
        plots_dir,
        input_size,
    )

    results_df = pd.DataFrame(final_results)

    print("\n" + "=" * 65)
    print("EXP-03 SESSION COMPLETED")
    print("=" * 65)

    if not results_df.empty:
        print(results_df.to_string(index=False))

    print("\nResults saved to:")
    print(output_dir.resolve())


# =========================================================
# 8. Entry point
# =========================================================

if __name__ == "__main__":
    main()
