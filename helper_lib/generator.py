import io

import torch
from PIL import Image
from torchvision.utils import make_grid


def _get_generator(model):
    """
    Accept either a GAN wrapper model or a generator-only model.
    """

    if hasattr(model, "generator"):
        return model.generator

    return model


def _set_random_seed(seed):
    """
    Set the random seed for reproducible image generation.
    """

    if seed is None:
        return

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _color_tensor_grid_to_pil(images, num_samples):
    """
    Convert RGB image tensors in the range [-1, 1] into a PIL grid.
    """

    images = images.detach().cpu()
    images = (images + 1.0) / 2.0
    images = images.clamp(0.0, 1.0)

    grid = make_grid(
        images,
        nrow=min(num_samples, 5),
        padding=2,
        normalize=False,
    )

    image_array = (
        grid.permute(1, 2, 0).numpy() * 255
    ).astype("uint8")

    return Image.fromarray(image_array, mode="RGB")


def tensor_to_pil_image(image_tensor):
    """
    Convert one generated MNIST tensor to a PIL image.

    Generator output range is [-1, 1] because of Tanh.
    This function converts it back to [0, 255].
    """

    image_tensor = image_tensor.detach().cpu()
    image_tensor = (image_tensor + 1) / 2
    image_tensor = image_tensor.clamp(0, 1)

    if image_tensor.dim() == 3:
        image_tensor = image_tensor.squeeze(0)

    image_array = (
        image_tensor.numpy() * 255
    ).astype("uint8")

    return Image.fromarray(image_array, mode="L")


def generate_samples(
    model,
    device="cpu",
    num_samples=10,
    latent_dim=100,
):
    """
    Generate a grid of MNIST-like GAN images.

    Returns:
        PIL.Image
    """

    generator = _get_generator(model)
    generator.to(device)
    generator.eval()

    with torch.no_grad():
        noise = torch.randn(
            num_samples,
            latent_dim,
            device=device,
        )

        generated_images = generator(noise)

        generated_images = (
            generated_images + 1
        ) / 2

        generated_images = generated_images.clamp(
            0,
            1,
        )

        grid = make_grid(
            generated_images,
            nrow=min(num_samples, 5),
            padding=2,
            normalize=False,
        )

        grid = grid.detach().cpu()

        if grid.shape[0] == 1:
            image_array = (
                grid.squeeze(0).numpy() * 255
            ).astype("uint8")

            image = Image.fromarray(
                image_array,
                mode="L",
            )

        else:
            image_array = (
                grid.permute(1, 2, 0).numpy() * 255
            ).astype("uint8")

            image = Image.fromarray(image_array)

    return image


def generate_single_image(
    model,
    device="cpu",
    latent_dim=100,
):
    """
    Generate one MNIST-like GAN image.

    Returns:
        PIL.Image
    """

    generator = _get_generator(model)
    generator.to(device)
    generator.eval()

    with torch.no_grad():
        noise = torch.randn(
            1,
            latent_dim,
            device=device,
        )

        generated_image = generator(noise)[0]

    return tensor_to_pil_image(generated_image)


def generate_energy_samples(
    model,
    device="cpu",
    num_samples=10,
    sampling_steps=200,
    step_size=10.0,
    noise_scale=0.005,
    gradient_clip=0.03,
    seed=None,
):
    """
    Generate CIFAR-10-like images using an Energy-Based Model.

    Images begin as uniform random noise and are updated toward
    lower energy using Langevin dynamics.
    """

    if num_samples < 1:
        raise ValueError(
            "num_samples must be at least 1"
        )

    if sampling_steps < 1:
        raise ValueError(
            "sampling_steps must be at least 1"
        )

    _set_random_seed(seed)

    model.to(device)

    was_training = model.training
    model.eval()

    parameter_gradient_states = [
        parameter.requires_grad
        for parameter in model.parameters()
    ]

    for parameter in model.parameters():
        parameter.requires_grad_(False)

    samples = torch.empty(
        num_samples,
        3,
        32,
        32,
        device=device,
    ).uniform_(-1.0, 1.0)

    with torch.enable_grad():
        for _ in range(sampling_steps):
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

    return _color_tensor_grid_to_pil(
        samples,
        num_samples,
    )


def generate_diffusion_samples(
    model,
    device="cpu",
    num_samples=10,
    diffusion_steps=100,
    beta_start=0.0001,
    beta_end=0.02,
    seed=None,
):
    """
    Generate CIFAR-10-like images using reverse diffusion.

    Images begin as samples from a standard normal distribution.
    The trained model predicts and removes noise at each timestep.

    Returns:
        PIL.Image
    """

    if num_samples < 1:
        raise ValueError(
            "num_samples must be at least 1"
        )

    if diffusion_steps < 2:
        raise ValueError(
            "diffusion_steps must be at least 2"
        )

    _set_random_seed(seed)

    model.to(device)
    model.eval()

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

    samples = torch.randn(
        num_samples,
        3,
        32,
        32,
        device=device,
    )

    with torch.no_grad():
        for timestep in reversed(
            range(diffusion_steps)
        ):
            timestep_batch = torch.full(
                size=(num_samples,),
                fill_value=timestep,
                device=device,
                dtype=torch.long,
            )

            predicted_noise = model(
                samples,
                timestep_batch,
            )

            beta_t = betas[timestep]
            alpha_t = alphas[timestep]
            alpha_bar_t = alpha_bars[timestep]

            model_mean = (
                1.0 / torch.sqrt(alpha_t)
            ) * (
                samples
                - (
                    beta_t
                    / torch.sqrt(
                        1.0 - alpha_bar_t
                    )
                )
                * predicted_noise
            )

            if timestep > 0:
                alpha_bar_previous = (
                    alpha_bars[timestep - 1]
                )

                posterior_variance = (
                    beta_t
                    * (
                        1.0
                        - alpha_bar_previous
                    )
                    / (
                        1.0
                        - alpha_bar_t
                    )
                )

                random_noise = torch.randn_like(
                    samples
                )

                samples = (
                    model_mean
                    + torch.sqrt(
                        posterior_variance.clamp(
                            min=1e-20
                        )
                    )
                    * random_noise
                )

            else:
                samples = model_mean

    return _color_tensor_grid_to_pil(
        samples,
        num_samples,
    )


def pil_image_to_bytes(
    image,
    image_format="PNG",
):
    """
    Convert a PIL image to bytes so FastAPI can return it.
    """

    image_buffer = io.BytesIO()

    image.save(
        image_buffer,
        format=image_format,
    )

    image_buffer.seek(0)

    return image_buffer