
from pathlib import Path

import torch


def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device,
    scaler,
    use_amp=True,
):
    model.train()

    total_loss = 0.0
    correct = 0
    total = 0

    amp_enabled = use_amp and device.type == "cuda"

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=amp_enabled,
        ):
            outputs = model(images)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    return (
        total_loss / total,
        100.0 * correct / total,
    )


@torch.no_grad()
def evaluate_model(
    model,
    loader,
    criterion,
    device,
    use_amp=True,
):
    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    all_predictions = []
    all_labels = []

    amp_enabled = use_amp and device.type == "cuda"

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.amp.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=amp_enabled,
        ):
            outputs = model(images)
            loss = criterion(outputs, labels)

        predictions = outputs.argmax(dim=1)

        total_loss += loss.item() * images.size(0)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

        all_predictions.extend(predictions.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    return {
        "loss": total_loss / total,
        "accuracy": 100.0 * correct / total,
        "predictions": all_predictions,
        "labels": all_labels,
    }


def save_training_checkpoint(
    path,
    model,
    optimizer,
    scaler,
    epoch,
    best_epoch,
    best_val_accuracy,
    history,
    experiment_id,
    model_name,
    seed,
):
    """
    Save complete training state so training can resume
    from the next epoch.
    """

    checkpoint = {
        "experiment_id": experiment_id,
        "model_name": model_name,
        "epoch": epoch,
        "best_epoch": best_epoch,
        "best_val_accuracy": best_val_accuracy,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "history": history,
        "seed": seed,
    }

    path = Path(path)
    temporary_path = path.with_name(path.name + ".tmp")

    torch.save(checkpoint, temporary_path)
    temporary_path.replace(path)


def load_training_checkpoint(
    path,
    model,
    optimizer,
    scaler,
    device,
):
    """
    Restore model, optimizer and AMP scaler states.
    """

    checkpoint = torch.load(
        path,
        map_location=device,
        weights_only=True,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    optimizer.load_state_dict(
        checkpoint["optimizer_state_dict"]
    )

    scaler_state = checkpoint.get("scaler_state_dict", {})

    if scaler_state:
        scaler.load_state_dict(scaler_state)

    return checkpoint
