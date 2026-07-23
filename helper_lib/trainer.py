import os
import torch
from tqdm import tqdm

from .evaluator import evaluate_model
from .checkpoints import save_checkpoint


def train_model(
    model,
    train_loader,
    val_loader,
    criterion,
    optimizer,
    device="cpu",
    epochs=10,
    checkpoint_dir="checkpoints",
):
    """
    Enhanced training loop with checkpoint functionality.

    This function:
    1. Trains the model for the specified number of epochs
    2. Tracks training loss and validation metrics
    3. Saves checkpoints after each epoch
    4. Saves the best performing model
    5. Returns the trained model
    """

    model.to(device)

    best_accuracy = 0.0

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0

        progress_bar = tqdm(
            train_loader,
            desc=f"Epoch {epoch + 1}/{epochs}",
            leave=True,
        )

        for images, labels in progress_bar:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            progress_bar.set_postfix({"train_loss": loss.item()})

        train_loss = running_loss / len(train_loader)

        val_loss, val_accuracy = evaluate_model(
            model,
            val_loader,
            criterion,
            device,
        )

        save_checkpoint(
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            loss=val_loss,
            accuracy=val_accuracy,
            checkpoint_dir=checkpoint_dir,
        )

        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            save_checkpoint(
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                loss=val_loss,
                accuracy=val_accuracy,
                checkpoint_dir=checkpoint_dir,
                filename="best_model.pth",
            )

        print(
            f"Epoch [{epoch + 1}/{epochs}] "
            f"Train Loss: {train_loss:.4f} "
            f"Val Loss: {val_loss:.4f} "
            f"Val Accuracy: {val_accuracy:.2f}%"
        )

    return model

def train_gan(
    model,
    data_loader,
    criterion=None,
    optimizer=None,
    device="cpu",
    epochs=10,
    latent_dim=100,
    lr=0.0002,
    checkpoint_dir="checkpoints",
):
    """
    Train a GAN model on image data.

    The model should be the GAN wrapper from helper_lib.model.
    It contains:
    - model.generator
    - model.discriminator

    This function trains the discriminator and generator separately.
    """

    os.makedirs(checkpoint_dir, exist_ok=True)

    model.to(device)
    model.generator.train()
    model.discriminator.train()

    if criterion is None:
        criterion = torch.nn.BCELoss()

    optimizer_G = torch.optim.Adam(
        model.generator.parameters(),
        lr=lr,
        betas=(0.5, 0.999),
    )

    optimizer_D = torch.optim.Adam(
        model.discriminator.parameters(),
        lr=lr,
        betas=(0.5, 0.999),
    )

    for epoch in range(epochs):
        generator_loss_total = 0.0
        discriminator_loss_total = 0.0

        progress_bar = tqdm(
            data_loader,
            desc=f"GAN Epoch {epoch + 1}/{epochs}",
            leave=True,
        )

        for batch in progress_bar:
            real_images = batch[0].to(device)
            batch_size = real_images.size(0)

            real_labels = torch.ones(batch_size, 1, device=device)
            fake_labels = torch.zeros(batch_size, 1, device=device)

            # -------------------------
            # Train Discriminator
            # -------------------------
            optimizer_D.zero_grad()

            real_outputs = model.discriminator(real_images)
            real_loss = criterion(real_outputs, real_labels)

            noise = torch.randn(batch_size, latent_dim, device=device)
            fake_images = model.generator(noise)

            fake_outputs = model.discriminator(fake_images.detach())
            fake_loss = criterion(fake_outputs, fake_labels)

            discriminator_loss = (real_loss + fake_loss) / 2
            discriminator_loss.backward()
            optimizer_D.step()

            # -------------------------
            # Train Generator
            # -------------------------
            optimizer_G.zero_grad()

            noise = torch.randn(batch_size, latent_dim, device=device)
            generated_images = model.generator(noise)
            generated_outputs = model.discriminator(generated_images)

            generator_loss = criterion(generated_outputs, real_labels)
            generator_loss.backward()
            optimizer_G.step()

            generator_loss_total += generator_loss.item()
            discriminator_loss_total += discriminator_loss.item()

            progress_bar.set_postfix(
                {
                    "D_loss": discriminator_loss.item(),
                    "G_loss": generator_loss.item(),
                }
            )

        avg_generator_loss = generator_loss_total / len(data_loader)
        avg_discriminator_loss = discriminator_loss_total / len(data_loader)

        print(
            f"Epoch [{epoch + 1}/{epochs}] "
            f"D Loss: {avg_discriminator_loss:.4f} "
            f"G Loss: {avg_generator_loss:.4f}"
        )

        torch.save(
            {
                "epoch": epoch + 1,
                "generator_state_dict": model.generator.state_dict(),
                "discriminator_state_dict": model.discriminator.state_dict(),
                "optimizer_G_state_dict": optimizer_G.state_dict(),
                "optimizer_D_state_dict": optimizer_D.state_dict(),
                "generator_loss": avg_generator_loss,
                "discriminator_loss": avg_discriminator_loss,
                "latent_dim": latent_dim,
            },
            os.path.join(checkpoint_dir, "gan_checkpoint.pth"),
        )

        torch.save(
            model.generator.state_dict(),
            os.path.join(checkpoint_dir, "gan_generator.pth"),
        )

    return model


class ReplayBuffer:
    """
    Persistent replay buffer for Energy-Based Model negative samples.

    Most negative samples begin from previously generated images.
    A small proportion is reinitialized from random noise to maintain
    sample diversity.
    """

    def __init__(
        self,
        buffer_size=10000,
        image_shape=(3, 32, 32),
    ):
        self.buffer_size = buffer_size
        self.image_shape = image_shape

        self.images = torch.empty(
            buffer_size,
            *image_shape,
        ).uniform_(-1.0, 1.0)

    def sample(
        self,
        batch_size,
        device,
        reinitialize_probability=0.05,
    ):
        indices = torch.randint(
            low=0,
            high=self.buffer_size,
            size=(batch_size,),
        )

        samples = (
            self.images[indices]
            .clone()
            .to(device)
        )

        random_mask = (
            torch.rand(
                batch_size,
                device=device,
            )
            < reinitialize_probability
        )

        number_random = int(
            random_mask.sum().item()
        )

        if number_random > 0:
            samples[random_mask] = torch.empty(
                number_random,
                *self.image_shape,
                device=device,
            ).uniform_(-1.0, 1.0)

        return samples, indices

    def update(
        self,
        indices,
        samples,
    ):
        self.images[indices] = (
            samples.detach().cpu()
        )


def langevin_sample(
    model,
    initial_images,
    steps=60,
    step_size=10.0,
    noise_scale=0.005,
    gradient_clip=0.03,
):
    """
    Generate negative images using Langevin dynamics.

    The model parameters are temporarily frozen. Gradients are
    computed only with respect to the input images.

    The images are repeatedly updated toward lower energy:

        image = image - step_size * energy_gradient + noise
    """

    was_training = model.training

    parameter_gradient_states = [
        parameter.requires_grad
        for parameter in model.parameters()
    ]

    model.eval()

    for parameter in model.parameters():
        parameter.requires_grad_(False)

    samples = (
        initial_images
        .detach()
        .clone()
    )

    with torch.enable_grad():
        for _ in range(steps):
            samples = samples.detach()

            with torch.no_grad():
                samples.add_(
                    noise_scale
                    * torch.randn_like(samples)
                )

                samples.clamp_(
                    -1.0,
                    1.0,
                )

            samples.requires_grad_(True)

            total_energy = model(samples).sum()

            image_gradients = torch.autograd.grad(
                outputs=total_energy,
                inputs=samples,
                create_graph=False,
                retain_graph=False,
            )[0]

            image_gradients = image_gradients.clamp(
                min=-gradient_clip,
                max=gradient_clip,
            )

            with torch.no_grad():
                samples = (
                    samples
                    - step_size * image_gradients
                )

                samples.clamp_(
                    -1.0,
                    1.0,
                )

    for parameter, requires_grad in zip(
        model.parameters(),
        parameter_gradient_states,
    ):
        parameter.requires_grad_(requires_grad)

    if was_training:
        model.train()

    return samples.detach()


def train_energy_model(
    model,
    data_loader,
    optimizer=None,
    device="cpu",
    epochs=10,
    learning_rate=0.0001,
    langevin_steps=60,
    langevin_step_size=10.0,
    langevin_noise_scale=0.005,
    langevin_gradient_clip=0.03,
    energy_regularization=0.1,
    replay_buffer_size=10000,
    reinitialize_probability=0.05,
    checkpoint_dir="checkpoints",
):
    """
    Train an Energy-Based Model on CIFAR-10.

    Real images should receive lower energy.
    Replay-buffer negative samples should receive higher energy.
    """

    os.makedirs(
        checkpoint_dir,
        exist_ok=True,
    )

    model.to(device)
    model.train()

    if optimizer is None:
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=learning_rate,
            betas=(0.0, 0.999),
        )

    replay_buffer = ReplayBuffer(
        buffer_size=replay_buffer_size,
        image_shape=(3, 32, 32),
    )

    for epoch in range(epochs):
        total_loss = 0.0
        total_real_energy = 0.0
        total_fake_energy = 0.0

        progress_bar = tqdm(
            data_loader,
            desc=(
                f"Energy Epoch "
                f"{epoch + 1}/{epochs}"
            ),
            leave=True,
        )

        for batch in progress_bar:
            real_images = batch[0].to(
                device,
                non_blocking=True,
            )

            batch_size = real_images.size(0)

            initial_negative_images, buffer_indices = (
                replay_buffer.sample(
                    batch_size=batch_size,
                    device=device,
                    reinitialize_probability=(
                        reinitialize_probability
                    ),
                )
            )

            negative_images = langevin_sample(
                model=model,
                initial_images=initial_negative_images,
                steps=langevin_steps,
                step_size=langevin_step_size,
                noise_scale=langevin_noise_scale,
                gradient_clip=(
                    langevin_gradient_clip
                ),
            )

            replay_buffer.update(
                indices=buffer_indices,
                samples=negative_images,
            )

            model.train()
            optimizer.zero_grad()

            real_energy = model(real_images)
            fake_energy = model(
                negative_images.detach()
            )

            contrastive_loss = (
                real_energy.mean()
                - fake_energy.mean()
            )

            regularization_loss = (
                energy_regularization
                * (
                    real_energy.pow(2).mean()
                    + fake_energy.pow(2).mean()
                )
            )

            loss = (
                contrastive_loss
                + regularization_loss
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0,
            )

            optimizer.step()

            real_energy_value = (
                real_energy.mean().item()
            )

            fake_energy_value = (
                fake_energy.mean().item()
            )

            energy_gap = (
                fake_energy_value
                - real_energy_value
            )

            total_loss += loss.item()
            total_real_energy += (
                real_energy_value
            )
            total_fake_energy += (
                fake_energy_value
            )

            progress_bar.set_postfix(
                {
                    "loss": f"{loss.item():.4f}",
                    "real_E": (
                        f"{real_energy_value:.3f}"
                    ),
                    "fake_E": (
                        f"{fake_energy_value:.3f}"
                    ),
                    "gap": f"{energy_gap:.3f}",
                }
            )

        number_of_batches = len(data_loader)

        average_loss = (
            total_loss / number_of_batches
        )

        average_real_energy = (
            total_real_energy
            / number_of_batches
        )

        average_fake_energy = (
            total_fake_energy
            / number_of_batches
        )

        average_energy_gap = (
            average_fake_energy
            - average_real_energy
        )

        print(
            f"Epoch [{epoch + 1}/{epochs}] "
            f"Loss: {average_loss:.4f} "
            f"Real Energy: "
            f"{average_real_energy:.4f} "
            f"Fake Energy: "
            f"{average_fake_energy:.4f} "
            f"Energy Gap: "
            f"{average_energy_gap:.4f}"
        )

        torch.save(
            {
                "epoch": epoch + 1,
                "model_state_dict": (
                    model.state_dict()
                ),
                "optimizer_state_dict": (
                    optimizer.state_dict()
                ),
                "loss": average_loss,
                "real_energy": (
                    average_real_energy
                ),
                "fake_energy": (
                    average_fake_energy
                ),
                "energy_gap": (
                    average_energy_gap
                ),
                "langevin_steps": (
                    langevin_steps
                ),
                "langevin_step_size": (
                    langevin_step_size
                ),
                "langevin_noise_scale": (
                    langevin_noise_scale
                ),
                "langevin_gradient_clip": (
                    langevin_gradient_clip
                ),
                "energy_regularization": (
                    energy_regularization
                ),
            },
            os.path.join(
                checkpoint_dir,
                "energy_checkpoint.pth",
            ),
        )

        torch.save(
            model.state_dict(),
            os.path.join(
                checkpoint_dir,
                "energy_model.pth",
            ),
        )

    return model


def _extract_schedule_values(
    schedule_values,
    timesteps,
    image_shape,
):
    """
    Select one diffusion schedule value for each image.
    """

    batch_size = timesteps.shape[0]

    selected_values = schedule_values.gather(
        0,
        timesteps,
    )

    return selected_values.reshape(
        batch_size,
        *([1] * (len(image_shape) - 1)),
    )


def train_diffusion(
    model,
    data_loader,
    criterion=None,
    optimizer=None,
    device="cpu",
    epochs=10,
    diffusion_steps=100,
    beta_start=0.0001,
    beta_end=0.02,
    learning_rate=0.0002,
    checkpoint_dir="checkpoints",
):
    """
    Train a diffusion model to predict image noise.
    """

    os.makedirs(
        checkpoint_dir,
        exist_ok=True,
    )

    model.to(device)
    model.train()

    if criterion is None:
        criterion = torch.nn.MSELoss()

    if optimizer is None:
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=learning_rate,
        )

    betas = torch.linspace(
        beta_start,
        beta_end,
        diffusion_steps,
        device=device,
    )

    alphas = 1.0 - betas

    alpha_bars = torch.cumprod(
        alphas,
        dim=0,
    )

    square_root_alpha_bars = torch.sqrt(
        alpha_bars,
    )

    square_root_one_minus_alpha_bars = (
        torch.sqrt(
            1.0 - alpha_bars,
        )
    )

    for epoch in range(epochs):
        total_loss = 0.0

        progress_bar = tqdm(
            data_loader,
            desc=(
                f"Diffusion Epoch "
                f"{epoch + 1}/{epochs}"
            ),
            leave=True,
        )

        for batch in progress_bar:
            clean_images = batch[0].to(
                device,
                non_blocking=True,
            )

            batch_size = clean_images.size(0)

            timesteps = torch.randint(
                low=0,
                high=diffusion_steps,
                size=(batch_size,),
                device=device,
                dtype=torch.long,
            )

            true_noise = torch.randn_like(
                clean_images,
            )

            alpha_bar_values = (
                _extract_schedule_values(
                    square_root_alpha_bars,
                    timesteps,
                    clean_images.shape,
                )
            )

            one_minus_alpha_bar_values = (
                _extract_schedule_values(
                    square_root_one_minus_alpha_bars,
                    timesteps,
                    clean_images.shape,
                )
            )

            noisy_images = (
                alpha_bar_values
                * clean_images
                + one_minus_alpha_bar_values
                * true_noise
            )

            predicted_noise = model(
                noisy_images,
                timesteps,
            )

            loss = criterion(
                predicted_noise,
                true_noise,
            )

            optimizer.zero_grad()
            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0,
            )

            optimizer.step()

            total_loss += loss.item()

            progress_bar.set_postfix(
                {
                    "loss": (
                        f"{loss.item():.4f}"
                    ),
                }
            )

        average_loss = (
            total_loss / len(data_loader)
        )

        print(
            f"Epoch [{epoch + 1}/{epochs}] "
            f"Diffusion Loss: "
            f"{average_loss:.4f}"
        )

        torch.save(
            {
                "epoch": epoch + 1,
                "model_state_dict": (
                    model.state_dict()
                ),
                "optimizer_state_dict": (
                    optimizer.state_dict()
                ),
                "loss": average_loss,
                "diffusion_steps": (
                    diffusion_steps
                ),
                "beta_start": beta_start,
                "beta_end": beta_end,
            },
            os.path.join(
                checkpoint_dir,
                "diffusion_checkpoint.pth",
            ),
        )

        torch.save(
            model.state_dict(),
            os.path.join(
                checkpoint_dir,
                "diffusion_model.pth",
            ),
        )

    return model