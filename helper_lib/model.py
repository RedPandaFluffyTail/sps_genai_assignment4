import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Assignment2CNN(nn.Module):
    """
    CNN architecture from Assignment 2.
    Kept so the previous /predict endpoint can still work.
    """

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(
                in_channels=3,
                out_channels=16,
                kernel_size=3,
                stride=1,
                padding=1,
            ),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(
                in_channels=16,
                out_channels=32,
                kernel_size=3,
                stride=1,
                padding=1,
            ),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 16 * 16, 100),
            nn.ReLU(),
            nn.Linear(100, 10),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


class Generator(nn.Module):
    """
    Assignment 3 GAN Generator.
    """

    def __init__(self, latent_dim=100):
        super().__init__()

        self.latent_dim = latent_dim
        self.fc = nn.Linear(latent_dim, 7 * 7 * 128)

        self.generator = nn.Sequential(
            nn.ConvTranspose2d(
                in_channels=128,
                out_channels=64,
                kernel_size=4,
                stride=2,
                padding=1,
            ),
            nn.BatchNorm2d(64),
            nn.ReLU(),

            nn.ConvTranspose2d(
                in_channels=64,
                out_channels=1,
                kernel_size=4,
                stride=2,
                padding=1,
            ),
            nn.Tanh(),
        )

    def forward(self, z):
        x = self.fc(z)
        x = x.view(z.size(0), 128, 7, 7)
        x = self.generator(x)
        return x


class Discriminator(nn.Module):
    """
    Assignment 3 GAN Discriminator.
    """

    def __init__(self):
        super().__init__()

        self.discriminator = nn.Sequential(
            nn.Conv2d(
                in_channels=1,
                out_channels=64,
                kernel_size=4,
                stride=2,
                padding=1,
            ),
            nn.LeakyReLU(0.2),

            nn.Conv2d(
                in_channels=64,
                out_channels=128,
                kernel_size=4,
                stride=2,
                padding=1,
            ),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2),

            nn.Flatten(),
            nn.Linear(128 * 7 * 7, 1),
            nn.Sigmoid(),
        )

    def forward(self, img):
        return self.discriminator(img)


class GAN(nn.Module):
    """
    Wrapper containing the Assignment 3 generator and discriminator.
    """

    def __init__(self, latent_dim=100):
        super().__init__()

        self.latent_dim = latent_dim
        self.generator = Generator(latent_dim=latent_dim)
        self.discriminator = Discriminator()


class EnergyModel(nn.Module):
    """
    Energy-Based Model for CIFAR-10 images.

    Input:
        Images with shape (batch_size, 3, 32, 32)

    Output:
        One scalar energy value for each image, shape (batch_size,)

    Lower energy should be assigned to images that resemble the
    training data. No sigmoid is used because an energy value does
    not need to be restricted to a probability range.
    """

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Conv2d(
                in_channels=3,
                out_channels=64,
                kernel_size=3,
                stride=2,
                padding=1,
            ),
            nn.SiLU(),

            nn.Conv2d(
                in_channels=64,
                out_channels=128,
                kernel_size=3,
                stride=2,
                padding=1,
            ),
            nn.GroupNorm(num_groups=8, num_channels=128),
            nn.SiLU(),

            nn.Conv2d(
                in_channels=128,
                out_channels=256,
                kernel_size=3,
                stride=2,
                padding=1,
            ),
            nn.GroupNorm(num_groups=8, num_channels=256),
            nn.SiLU(),

            nn.Conv2d(
                in_channels=256,
                out_channels=256,
                kernel_size=3,
                stride=2,
                padding=1,
            ),
            nn.GroupNorm(num_groups=8, num_channels=256),
            nn.SiLU(),

            nn.AdaptiveAvgPool2d(output_size=1),
            nn.Flatten(),
            nn.Linear(256, 1),
        )

    def forward(self, images):
        energy = self.network(images)
        return energy.squeeze(-1)


class SinusoidalPositionEmbeddings(nn.Module):
    """
    Convert diffusion timesteps into sinusoidal embeddings.
    """

    def __init__(self, embedding_dim):
        super().__init__()
        self.embedding_dim = embedding_dim

    def forward(self, timesteps):
        half_dim = self.embedding_dim // 2

        scale = math.log(10000) / max(half_dim - 1, 1)

        frequencies = torch.exp(
            torch.arange(
                half_dim,
                device=timesteps.device,
                dtype=torch.float32,
            )
            * -scale
        )

        embeddings = timesteps.float().unsqueeze(1) * frequencies.unsqueeze(0)

        embeddings = torch.cat(
            (embeddings.sin(), embeddings.cos()),
            dim=1,
        )

        if embeddings.shape[1] < self.embedding_dim:
            embeddings = F.pad(embeddings, (0, 1))

        return embeddings


class DiffusionResidualBlock(nn.Module):
    """
    Residual convolution block that also receives a timestep embedding.
    """

    def __init__(self, in_channels, out_channels, time_embedding_dim):
        super().__init__()

        self.conv1 = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=3,
            padding=1,
        )
        self.norm1 = nn.GroupNorm(
            num_groups=8,
            num_channels=out_channels,
        )

        self.conv2 = nn.Conv2d(
            in_channels=out_channels,
            out_channels=out_channels,
            kernel_size=3,
            padding=1,
        )
        self.norm2 = nn.GroupNorm(
            num_groups=8,
            num_channels=out_channels,
        )

        self.time_projection = nn.Linear(
            time_embedding_dim,
            out_channels,
        )

        if in_channels == out_channels:
            self.residual_connection = nn.Identity()
        else:
            self.residual_connection = nn.Conv2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=1,
            )

    def forward(self, images, time_embedding):
        residual = self.residual_connection(images)

        x = self.conv1(images)
        x = self.norm1(x)
        x = F.silu(x)

        time_features = self.time_projection(time_embedding)
        time_features = time_features[:, :, None, None]

        x = x + time_features

        x = self.conv2(x)
        x = self.norm2(x)
        x = F.silu(x)

        return x + residual


class DiffusionModel(nn.Module):
    """
    Lightweight U-Net-style diffusion model for CIFAR-10.

    Inputs:
        noisy_images: shape (batch_size, 3, 32, 32)
        timesteps: shape (batch_size,)

    Output:
        Predicted noise with shape (batch_size, 3, 32, 32)
    """

    def __init__(
        self,
        image_channels=3,
        base_channels=64,
        time_embedding_dim=128,
    ):
        super().__init__()

        self.time_embedding = nn.Sequential(
            SinusoidalPositionEmbeddings(time_embedding_dim),
            nn.Linear(time_embedding_dim, time_embedding_dim),
            nn.SiLU(),
            nn.Linear(time_embedding_dim, time_embedding_dim),
        )

        self.input_convolution = nn.Conv2d(
            in_channels=image_channels,
            out_channels=base_channels,
            kernel_size=3,
            padding=1,
        )

        self.down_block_1 = DiffusionResidualBlock(
            in_channels=base_channels,
            out_channels=base_channels,
            time_embedding_dim=time_embedding_dim,
        )

        self.downsample_1 = nn.Conv2d(
            in_channels=base_channels,
            out_channels=base_channels * 2,
            kernel_size=4,
            stride=2,
            padding=1,
        )

        self.down_block_2 = DiffusionResidualBlock(
            in_channels=base_channels * 2,
            out_channels=base_channels * 2,
            time_embedding_dim=time_embedding_dim,
        )

        self.downsample_2 = nn.Conv2d(
            in_channels=base_channels * 2,
            out_channels=base_channels * 4,
            kernel_size=4,
            stride=2,
            padding=1,
        )

        self.middle_block_1 = DiffusionResidualBlock(
            in_channels=base_channels * 4,
            out_channels=base_channels * 4,
            time_embedding_dim=time_embedding_dim,
        )

        self.middle_block_2 = DiffusionResidualBlock(
            in_channels=base_channels * 4,
            out_channels=base_channels * 4,
            time_embedding_dim=time_embedding_dim,
        )

        self.upsample_2 = nn.ConvTranspose2d(
            in_channels=base_channels * 4,
            out_channels=base_channels * 2,
            kernel_size=4,
            stride=2,
            padding=1,
        )

        self.up_block_2 = DiffusionResidualBlock(
            in_channels=base_channels * 4,
            out_channels=base_channels * 2,
            time_embedding_dim=time_embedding_dim,
        )

        self.upsample_1 = nn.ConvTranspose2d(
            in_channels=base_channels * 2,
            out_channels=base_channels,
            kernel_size=4,
            stride=2,
            padding=1,
        )

        self.up_block_1 = DiffusionResidualBlock(
            in_channels=base_channels * 2,
            out_channels=base_channels,
            time_embedding_dim=time_embedding_dim,
        )

        self.output_layer = nn.Sequential(
            nn.GroupNorm(
                num_groups=8,
                num_channels=base_channels,
            ),
            nn.SiLU(),
            nn.Conv2d(
                in_channels=base_channels,
                out_channels=image_channels,
                kernel_size=3,
                padding=1,
            ),
        )

    def forward(self, noisy_images, timesteps):
        time_embedding = self.time_embedding(timesteps)

        x = self.input_convolution(noisy_images)

        skip_1 = self.down_block_1(x, time_embedding)

        x = self.downsample_1(skip_1)
        skip_2 = self.down_block_2(x, time_embedding)

        x = self.downsample_2(skip_2)

        x = self.middle_block_1(x, time_embedding)
        x = self.middle_block_2(x, time_embedding)

        x = self.upsample_2(x)
        x = torch.cat((x, skip_2), dim=1)
        x = self.up_block_2(x, time_embedding)

        x = self.upsample_1(x)
        x = torch.cat((x, skip_1), dim=1)
        x = self.up_block_1(x, time_embedding)

        return self.output_layer(x)


def get_model(model_name: str):
    """
    Return the requested model.
    """

    normalized_name = model_name.strip().lower()

    if normalized_name == "cnn":
        return Assignment2CNN()

    if normalized_name == "gan":
        return GAN(latent_dim=100)

    if normalized_name in {"energy", "energy_model", "ebm"}:
        return EnergyModel()

    if normalized_name in {"diffusion", "diffusion_model"}:
        return DiffusionModel()

    raise ValueError(f"Unknown model name: {model_name}")