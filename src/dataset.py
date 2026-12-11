
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


CIFAR10_CLASSES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]


def get_cifar10_dataloaders(
    data_dir="./data",
    batch_size=32,
    validation_split=0.10,
    num_workers=0,
    seed=42,
    input_size=224,
):
    """
    Load CIFAR-10 and create training, validation
    and test DataLoaders.

    Training:   45,000 images
    Validation:  5,000 images
    Testing:    10,000 images

    input_size controls the output image dimensions.
    """

    if input_size <= 0:
        raise ValueError("input_size must be positive.")

    # ImageNet normalization for pretrained models.
    imagenet_mean = (0.485, 0.456, 0.406)
    imagenet_std = (0.229, 0.224, 0.225)

    # Training transformations.
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.Resize((input_size, input_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            imagenet_mean,
            imagenet_std,
        ),
    ])

    # Validation and testing transformations.
    evaluation_transform = transforms.Compose([
        transforms.Resize((input_size, input_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            imagenet_mean,
            imagenet_std,
        ),
    ])

    # Separate dataset objects allow different transforms.
    train_full = datasets.CIFAR10(
        root=data_dir,
        train=True,
        download=False,
        transform=train_transform,
    )

    validation_full = datasets.CIFAR10(
        root=data_dir,
        train=True,
        download=False,
        transform=evaluation_transform,
    )

    test_dataset = datasets.CIFAR10(
        root=data_dir,
        train=False,
        download=False,
        transform=evaluation_transform,
    )

    # Reproducible train/validation split.
    generator = torch.Generator().manual_seed(seed)

    indices = torch.randperm(
        len(train_full),
        generator=generator,
    ).tolist()

    validation_size = int(
        len(train_full) * validation_split
    )

    validation_indices = indices[:validation_size]
    training_indices = indices[validation_size:]

    train_dataset = Subset(
        train_full,
        training_indices,
    )

    validation_dataset = Subset(
        validation_full,
        validation_indices,
    )

    # Windows-friendly DataLoader configuration.
    loader_options = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
    }

    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        **loader_options,
    )

    validation_loader = DataLoader(
        validation_dataset,
        shuffle=False,
        **loader_options,
    )

    test_loader = DataLoader(
        test_dataset,
        shuffle=False,
        **loader_options,
    )

    return (
        train_loader,
        validation_loader,
        test_loader,
    )
