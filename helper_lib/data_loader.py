import torch
from torchvision import datasets, transforms


def get_data_loader(
    dataset_name: str = "CIFAR10",
    data_dir: str = "./data",
    batch_size: int = 64,
    train: bool = True,
    image_size: int = 32,
    normalization: str = "generation",
    num_workers: int = 0,
):
    """
    Create and return a CIFAR-10 data loader.

    Parameters
    ----------
    dataset_name:
        Currently only CIFAR10 is supported.

    data_dir:
        Directory where CIFAR-10 is downloaded and stored.

    batch_size:
        Number of images in each batch.

    train:
        True loads the training set.
        False loads the test set.

    image_size:
        Assignment 4 uses the original CIFAR-10 size of 32 x 32.
        Assignment 2 can still request 64 x 64.

    normalization:
        "generation":
            Maps image values from [0, 1] to approximately [-1, 1].
            Use this for EBM and Diffusion.

        "classification":
            Uses CIFAR-10 channel mean and standard deviation.
            This preserves the Assignment 2 preprocessing.
    """

    if dataset_name.upper() != "CIFAR10":
        raise ValueError(
            f"Unsupported dataset: {dataset_name}. "
            "Only CIFAR10 is currently supported."
        )

    if normalization == "generation":
        normalize_transform = transforms.Normalize(
            mean=(0.5, 0.5, 0.5),
            std=(0.5, 0.5, 0.5),
        )

    elif normalization == "classification":
        normalize_transform = transforms.Normalize(
            mean=(0.4914, 0.4822, 0.4465),
            std=(0.2470, 0.2435, 0.2616),
        )

    else:
        raise ValueError(
            "normalization must be either "
            "'generation' or 'classification'"
        )

    transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            normalize_transform,
        ]
    )

    dataset = datasets.CIFAR10(
        root=data_dir,
        train=train,
        download=True,
        transform=transform,
    )

    data_loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )

    return data_loader