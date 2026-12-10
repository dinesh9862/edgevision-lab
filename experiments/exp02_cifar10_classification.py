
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


# ---------------------------------------------------------
# 1. Reproducibility
# ---------------------------------------------------------

def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------
# 2. Save training history
# ---------------------------------------------------------

def save_history(history, model_name, metrics_dir, all_histories):

    all_histories[model_name] = history

    # Save individual model history.
    individual_path = metrics_dir / f"{model_name}_history.csv"

    pd.DataFrame(history).to_csv(
        individual_path,
        index=False,
    )

    # Save combined history for all models.
    combined_history = []

    for model_history in all_histories.values():
        combined_history.extend(model_history)

    if combined_history:
        pd.DataFrame(combined_history).to_csv(
            metrics_dir / "training_history.csv",
            index=False,
        )


# ---------------------------------------------------------
# 3. Save comparison results
# ---------------------------------------------------------

def save_results(final_results, metrics_dir):

    results_path = metrics_dir / "classification_results.json"

    with open(results_path, "w") as file:
        json.dump(final_results, file, indent=4)

    pd.DataFrame(final_results).to_csv(
        metrics_dir / "classification_results.csv",
        index=False,
    )


# ---------------------------------------------------------
# 4. Generate plots
# ---------------------------------------------------------

def save_plots(all_histories, plots_dir):

    # Training and validation loss.
    plt.figure(figsize=(10, 6))

    for model_name, history in all_histories.items():

        if not history:
            continue

        plt.plot(
            [item["epoch"] for item in history],
            [item["train_loss"] for item in history],
            label=f"{model_name} - train",
        )

        plt.plot(
            [item["epoch"] for item in history],
            [item["validation_loss"] for item in history],
            linestyle="--",
            label=f"{model_name} - validation",
        )

    plt.xlabel("Epoch")
    plt.ylabel("Cross-Entropy Loss")
    plt.title("EXP-02: Training and Validation Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        plots_dir / "training_loss.png",
        dpi=300,
    )

    plt.close()

    # Validation accuracy.
    plt.figure(figsize=(10, 6))

    for model_name, history in all_histories.items():

        if not history:
            continue

        plt.plot(
            [item["epoch"] for item in history],
            [item["validation_accuracy"] for item in history],
            marker="o",
            label=model_name,
        )

    plt.xlabel("Epoch")
    plt.ylabel("Validation Accuracy (%)")
    plt.title("EXP-02: Validation Accuracy")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        plots_dir / "validation_accuracy.png",
        dpi=300,
    )

    plt.close()


# ---------------------------------------------------------
# 5. Load existing experiment results
# ---------------------------------------------------------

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

    results_path = metrics_dir / "classification_results.json"

    if results_path.exists():

        with open(results_path, "r") as file:
            final_results = json.load(file)

    return all_histories, final_results


# ---------------------------------------------------------
# 6. Main experiment
# ---------------------------------------------------------

def main():

    # -----------------------------------------------------
    # Load configuration
    # -----------------------------------------------------

    with open("configs/exp02.yaml", "r") as file:
        config = yaml.safe_load(file)

    experiment_id = config["experiment"]["id"]

    dataset_config = config["dataset"]
    training_config = config["training"]

    seed = training_config["seed"]

    set_seed(seed)

    device = torch.device(
        config["hardware"]["device"]
        if torch.cuda.is_available()
        else "cpu"
    )

    use_amp = (
        config["hardware"]["mixed_precision"]
        and device.type == "cuda"
    )

    print("=" * 60)
    print(f"{experiment_id}: CIFAR-10 Classification")
    print("=" * 60)

    print("Device:", device)

    print(
        "GPU:",
        torch.cuda.get_device_name(0)
        if device.type == "cuda"
        else "CPU",
    )

    print("Mixed precision:", use_amp)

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
    # Load previous results
    # -----------------------------------------------------

    all_histories, final_results = load_previous_results(
        metrics_dir
    )

    # -----------------------------------------------------
    # Load CIFAR-10
    # -----------------------------------------------------

    train_loader, val_loader, test_loader = (
        get_cifar10_dataloaders(
            data_dir=dataset_config["root"],
            batch_size=training_config["batch_size"],
            validation_split=dataset_config["validation_split"],
            num_workers=training_config["num_workers"],
            seed=seed,
        )
    )

    print("\nDataset loaded")

    print("Training images:", len(train_loader.dataset))
    print("Validation images:", len(val_loader.dataset))
    print("Test images:", len(test_loader.dataset))

    # -----------------------------------------------------
    # Training configuration
    # -----------------------------------------------------

    criterion = nn.CrossEntropyLoss()

    epochs = training_config["epochs"]
    learning_rate = training_config["learning_rate"]
    weight_decay = training_config["weight_decay"]

    # -----------------------------------------------------
    # Train each architecture
    # -----------------------------------------------------

    for model_name in config["models"]:

        print("\n" + "=" * 60)
        print("Training:", model_name)
        print("=" * 60)

        # Create model.
        model = create_classification_model(
            model_name=model_name,
            device=device,
            num_classes=dataset_config["num_classes"],
        )

        # Optimizer.
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )

        # Automatic mixed precision scaler.
        scaler = torch.amp.GradScaler(
            "cuda",
            enabled=use_amp,
        )

        # Checkpoint paths.
        best_checkpoint_path = (
            checkpoint_dir / f"{model_name}_best.pth"
        )

        last_checkpoint_path = (
            checkpoint_dir / f"{model_name}_last.pth"
        )

        # Initial training state.
        best_val_accuracy = 0.0
        best_epoch = 0
        history = []
        start_epoch = 1

        # -------------------------------------------------
        # Resume from latest complete checkpoint
        # -------------------------------------------------

        if last_checkpoint_path.exists():

            print("\nFound latest training checkpoint.")

            saved_checkpoint = load_training_checkpoint(
                path=last_checkpoint_path,
                model=model,
                optimizer=optimizer,
                scaler=scaler,
                device=device,
            )

            if saved_checkpoint["experiment_id"] != experiment_id:
                raise ValueError(
                    "Checkpoint experiment ID does not match configuration."
                )

            if saved_checkpoint["model_name"] != model_name:
                raise ValueError(
                    "Checkpoint model name does not match current model."
                )

            start_epoch = saved_checkpoint["epoch"] + 1

            best_epoch = saved_checkpoint["best_epoch"]

            best_val_accuracy = saved_checkpoint["best_val_accuracy"]

            history = saved_checkpoint["history"]

            print("Resuming from completed epoch:", saved_checkpoint["epoch"])
            print("Next epoch:", start_epoch)
            print("Best validation accuracy:", f"{best_val_accuracy:.2f}%")

        # -------------------------------------------------
        # Warm-start from the original best-only checkpoint
        # -------------------------------------------------

        elif best_checkpoint_path.exists():

            print("\nFound previous best-model checkpoint.")

            saved_checkpoint = torch.load(
                best_checkpoint_path,
                map_location=device,
                weights_only=True,
            )

            if saved_checkpoint["experiment_id"] != experiment_id:
                raise ValueError(
                    "Checkpoint experiment ID does not match configuration."
                )

            if saved_checkpoint["model_name"] != model_name:
                raise ValueError(
                    "Checkpoint model name does not match current model."
                )

            model.load_state_dict(
                saved_checkpoint["model_state_dict"]
            )

            best_epoch = saved_checkpoint["epoch"]

            best_val_accuracy = saved_checkpoint["validation_accuracy"]

            start_epoch = best_epoch + 1

            history = all_histories.get(model_name, [])

            # Recover the recorded history from the interrupted
            # original MobileNetV2 run.
            if (
                not history
                and model_name == "mobilenet_v2"
                and best_epoch == 2
            ):

                history = [
                    {
                        "model": "mobilenet_v2",
                        "epoch": 1,
                        "train_loss": 0.5484,
                        "train_accuracy": 82.28,
                        "validation_loss": 0.2281,
                        "validation_accuracy": 92.12,
                        "epoch_time_seconds": 145.2,
                    },
                    {
                        "model": "mobilenet_v2",
                        "epoch": 2,
                        "train_loss": 0.2459,
                        "train_accuracy": 91.86,
                        "validation_loss": 0.1856,
                        "validation_accuracy": 93.44,
                        "epoch_time_seconds": 116.3,
                    },
                ]

            print("Warm-starting from epoch:", best_epoch)
            print(
                "Previous validation accuracy:",
                f"{best_val_accuracy:.2f}%",
            )

            print(
                "Optimizer state is new because the original "
                "checkpoint did not contain it."
            )

            # Persist recovered history before starting training.
            save_history(
                history,
                model_name,
                metrics_dir,
                all_histories,
            )

        else:

            print("\nNo previous checkpoint found.")
            print("Starting training from Epoch 1.")

        # -------------------------------------------------
        # Epoch loop
        # -------------------------------------------------

        for epoch in range(start_epoch, epochs + 1):

            start_time = time.perf_counter()

            # Training.
            train_loss, train_accuracy = train_one_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
                device,
                scaler,
                use_amp,
            )

            # Validation.
            validation = evaluate_model(
                model,
                val_loader,
                criterion,
                device,
                use_amp,
            )

            elapsed = time.perf_counter() - start_time

            # Record metrics.
            epoch_record = {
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
            # Save best model
            # ---------------------------------------------

            if validation["accuracy"] > best_val_accuracy:

                best_val_accuracy = validation["accuracy"]
                best_epoch = epoch

                torch.save(
                    {
                        "experiment_id": experiment_id,
                        "model_name": model_name,
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "validation_accuracy": best_val_accuracy,
                        "seed": seed,
                    },
                    best_checkpoint_path,
                )

                print("New best model saved.")

            # ---------------------------------------------
            # Save latest complete training checkpoint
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

            # Save history after every epoch.
            save_history(
                history,
                model_name,
                metrics_dir,
                all_histories,
            )

            print(
                "Training checkpoint saved:",
                last_checkpoint_path.name,
            )

            # Update plots after every epoch.
            save_plots(
                all_histories,
                plots_dir,
            )

        # -------------------------------------------------
        # Load best checkpoint for final test evaluation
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

        model.load_state_dict(
            best_checkpoint["model_state_dict"]
        )

        best_epoch = best_checkpoint["epoch"]

        best_val_accuracy = best_checkpoint["validation_accuracy"]

        # -------------------------------------------------
        # Final test evaluation
        # -------------------------------------------------

        print("\nEvaluating best model on test dataset...")

        test_result = evaluate_model(
            model,
            test_loader,
            criterion,
            device,
            use_amp,
        )

        print("\nBest validation epoch:", best_epoch)

        print(
            "Best validation accuracy:",
            f"{best_val_accuracy:.2f}%",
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

        with open(report_path, "w") as file:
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
            predictions_dir / f"{model_name}_confusion_matrix.csv"
        )

        pd.DataFrame(
            matrix,
            index=CIFAR10_CLASSES,
            columns=CIFAR10_CLASSES,
        ).to_csv(matrix_path)

        # -------------------------------------------------
        # Save final comparison result
        # -------------------------------------------------

        model_result = {
            "experiment_id": experiment_id,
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

        # Replace older result for this architecture.
        final_results = [
            result
            for result in final_results
            if result["model"] != model_name
        ]

        final_results.append(model_result)

        # Save immediately after each model.
        save_results(
            final_results,
            metrics_dir,
        )

        print("\nModel evaluation completed:", model_name)

        # -------------------------------------------------
        # Release memory
        # -------------------------------------------------

        del model
        del optimizer
        del scaler

        if device.type == "cuda":
            torch.cuda.empty_cache()

    # -----------------------------------------------------
    # Final plots and reports
    # -----------------------------------------------------

    save_plots(
        all_histories,
        plots_dir,
    )

    results_df = pd.DataFrame(final_results)

    print("\n" + "=" * 60)
    print("EXP-02 SESSION COMPLETED")
    print("=" * 60)

    if not results_df.empty:
        print(results_df.to_string(index=False))

    print("\nResults saved to:", output_dir.resolve())


# ---------------------------------------------------------
# Entry point
# ---------------------------------------------------------

if __name__ == "__main__":
    main()
