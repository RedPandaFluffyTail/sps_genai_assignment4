import argparse
import os

import torch
from torch.utils.data import DataLoader, Subset

from helper_lib.data_loader import get_data_loader
from helper_lib.model import get_model
from helper_lib.trainer import train_diffusion, train_energy_model


def create_training_loader(
    batch_size: int,
    subset_size: int | None,
) -> DataLoader:
    """
    Load CIFAR-10 images normalized to [-1, 1].

    A subset can be used for a quick smoke test before full training.
    """

    full_loader = get_data_loader(
        dataset_name="CIFAR10",
        data_dir="./data",
        batch_size=batch_size,
        train=True,
        image_size=32,
        normalization="generation",
        num_workers=0,
    )

    if subset_size is None:
        return full_loader

    subset_size = min(subset_size, len(full_loader.dataset))

    subset = Subset(
        full_loader.dataset,
        range(subset_size),
    )

    return DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )


def train_energy(
    data_loader: DataLoader,
    device: torch.device,
    epochs: int,
    smoke_test: bool,
) -> None:
    print("\nStarting Energy-Based Model training")

    model = get_model("Energy")

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print(f"Energy model parameters: {parameter_count:,}")

    train_energy_model(
    model=model,
    data_loader=data_loader,
    device=device,
    epochs=epochs,
    learning_rate=0.0001,
    langevin_steps=5 if smoke_test else 60,
    langevin_step_size=10.0,
    langevin_noise_scale=0.005,
    langevin_gradient_clip=0.03,
    energy_regularization=0.1,
    replay_buffer_size=1024 if smoke_test else 10000,
    reinitialize_probability=0.05,
    checkpoint_dir="checkpoints",
    )

    print(
        "Energy model saved to "
        "checkpoints/energy_model.pth"
    )


def train_diffusion_model(
    data_loader: DataLoader,
    device: torch.device,
    epochs: int,
    smoke_test: bool,
) -> None:
    print("\nStarting Diffusion Model training")

    model = get_model("Diffusion")

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print(f"Diffusion model parameters: {parameter_count:,}")

    train_diffusion(
        model=model,
        data_loader=data_loader,
        device=device,
        epochs=epochs,
        diffusion_steps=20 if smoke_test else 100,
        beta_start=0.0001,
        beta_end=0.02,
        learning_rate=0.0002,
        checkpoint_dir="checkpoints",
    )

    print(
        "Diffusion model saved to "
        "checkpoints/diffusion_model.pth"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Train CIFAR-10 Energy-Based and Diffusion models."
        )
    )

    parser.add_argument(
        "--model",
        choices=["energy", "diffusion", "both"],
        default="both",
        help="Select which model to train.",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=1,
        help="Number of training epochs.",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Training batch size.",
    )

    parser.add_argument(
        "--subset-size",
        type=int,
        default=None,
        help=(
            "Optional number of CIFAR-10 images to use. "
            "Leave empty to use the full dataset."
        ),
    )

    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help=(
            "Use lightweight sampling settings for a quick test."
        ),
    )

    args = parser.parse_args()

    if args.epochs < 1:
        raise ValueError("--epochs must be at least 1")

    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least 1")

    if args.subset_size is not None and args.subset_size < 1:
        raise ValueError("--subset-size must be at least 1")

    os.makedirs("checkpoints", exist_ok=True)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 60)
    print("Assignment 4 Training")
    print("=" * 60)
    print(f"Device: {device}")

    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    print(f"Selected model: {args.model}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Subset size: {args.subset_size}")
    print(f"Smoke test: {args.smoke_test}")

    data_loader = create_training_loader(
        batch_size=args.batch_size,
        subset_size=args.subset_size,
    )

    print(f"Training images: {len(data_loader.dataset)}")
    print(f"Batches per epoch: {len(data_loader)}")

    if args.model in {"energy", "both"}:
        train_energy(
            data_loader=data_loader,
            device=device,
            epochs=args.epochs,
            smoke_test=args.smoke_test,
        )

    if args.model in {"diffusion", "both"}:
        train_diffusion_model(
            data_loader=data_loader,
            device=device,
            epochs=args.epochs,
            smoke_test=args.smoke_test,
        )

    print("\nTraining completed successfully.")


if __name__ == "__main__":
    main()