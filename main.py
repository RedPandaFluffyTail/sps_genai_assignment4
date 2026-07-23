from pathlib import Path
import io

import spacy
import torch
import torch.nn.functional as F
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from PIL import Image
from pydantic import BaseModel
from torchvision import transforms

from app.bigram_model import BigramModel
from helper_lib.generator import (
    generate_diffusion_samples,
    generate_energy_samples,
    generate_samples,
    generate_single_image,
    pil_image_to_bytes,
)
from helper_lib.model import get_model


# ---------------------------------------------------------
# Application configuration
# ---------------------------------------------------------

app = FastAPI(
    title="Assignment 4 API",
    description=(
        "FastAPI application with text generation, CIFAR-10 "
        "classification, GAN image generation, Energy-Based Model "
        "generation, and Diffusion Model generation."
    ),
    version="4.0.0",
)

BASE_DIR = Path(__file__).resolve().parent
APP_DIR = BASE_DIR / "app"
CHECKPOINT_DIR = BASE_DIR / "checkpoints"

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(f"API inference device: {device}")


# ---------------------------------------------------------
# Assignment 1: Bigram text generation
# ---------------------------------------------------------

corpus = [
    "The Count of Monte Cristo is a novel written by Alexandre Dumas",
    (
        "It tells the story of Edmond Dantes who is falsely "
        "imprisoned and later seeks revenge"
    ),
    "This is another example sentence",
    "We are generating text based on bigram probabilities",
    "Bigram models are simple but effective",
]

bigram_model = BigramModel(corpus)


class TextGenerationRequest(BaseModel):
    start_word: str
    length: int


class EmbeddingRequest(BaseModel):
    query_word: str


nlp = None


def get_spacy_model():
    """
    Load the spaCy model only when the embeddings endpoint is called.
    """

    global nlp

    if nlp is None:
        try:
            nlp = spacy.load("en_core_web_lg")
        except OSError as exc:
            raise HTTPException(
                status_code=500,
                detail=(
                    "spaCy model en_core_web_lg is not installed."
                ),
            ) from exc

    return nlp


# ---------------------------------------------------------
# Assignment 2: CIFAR-10 classification model
# ---------------------------------------------------------

CLASS_NAMES = [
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

cnn_model = None
cnn_model_path = APP_DIR / "cifar10_cnn.pth"

if cnn_model_path.exists():
    cnn_model = get_model("CNN")

    cnn_model.load_state_dict(
        torch.load(
            cnn_model_path,
            map_location=device,
        )
    )

    cnn_model.to(device)
    cnn_model.eval()

else:
    print(
        "Warning: app/cifar10_cnn.pth was not found. "
        "The classification endpoint will be unavailable."
    )


image_transform = transforms.Compose(
    [
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.4914, 0.4822, 0.4465),
            std=(0.2470, 0.2435, 0.2616),
        ),
    ]
)


# ---------------------------------------------------------
# Assignment 3: GAN image generation model
# ---------------------------------------------------------

gan_model_path = APP_DIR / "gan_generator.pth"

gan_model = get_model("GAN")

if gan_model_path.exists():
    gan_model.generator.load_state_dict(
        torch.load(
            gan_model_path,
            map_location=device,
        )
    )

    gan_model_loaded = True

else:
    gan_model_loaded = False

    print(
        "Warning: app/gan_generator.pth was not found. "
        "The GAN endpoint will use an untrained generator."
    )

gan_model.to(device)
gan_model.generator.eval()


# ---------------------------------------------------------
# Assignment 4: Energy-Based Model
# ---------------------------------------------------------

energy_model = get_model("Energy")

energy_model_paths = [
    CHECKPOINT_DIR / "energy_model.pth",
    APP_DIR / "energy_model.pth",
]

energy_model_path = next(
    (
        path
        for path in energy_model_paths
        if path.exists()
    ),
    None,
)

if energy_model_path is not None:
    energy_model.load_state_dict(
        torch.load(
            energy_model_path,
            map_location=device,
        )
    )

    energy_model.to(device)
    energy_model.eval()
    energy_model_loaded = True

    print(
        f"Energy model loaded from: {energy_model_path}"
    )

else:
    energy_model_loaded = False

    print(
        "Warning: energy_model.pth was not found. "
        "The Energy-Based Model endpoint will be unavailable."
    )


# ---------------------------------------------------------
# Assignment 4: Diffusion Model
# ---------------------------------------------------------

diffusion_model = get_model("Diffusion")

diffusion_model_paths = [
    CHECKPOINT_DIR / "diffusion_model.pth",
    APP_DIR / "diffusion_model.pth",
]

diffusion_model_path = next(
    (
        path
        for path in diffusion_model_paths
        if path.exists()
    ),
    None,
)

if diffusion_model_path is not None:
    diffusion_model.load_state_dict(
        torch.load(
            diffusion_model_path,
            map_location=device,
        )
    )

    diffusion_model.to(device)
    diffusion_model.eval()
    diffusion_model_loaded = True

    print(
        f"Diffusion model loaded from: "
        f"{diffusion_model_path}"
    )

else:
    diffusion_model_loaded = False

    print(
        "Warning: diffusion_model.pth was not found. "
        "The Diffusion Model endpoint will be unavailable."
    )


# ---------------------------------------------------------
# General endpoints
# ---------------------------------------------------------

@app.get("/")
def read_root():
    return {
        "message": "Assignment 4 API is running",
        "device": str(device),
        "endpoints": [
            "/health",
            "/generate",
            "/embeddings",
            "/predict",
            "/generate_gan_image",
            "/generate_gan_grid",
            "/generate_energy_image",
            "/generate_diffusion_image",
        ],
    }


@app.get("/health")
def health_check():
    """
    Check whether the API and model checkpoints loaded correctly.
    """

    return {
        "status": "ok",
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "cnn_model_loaded": cnn_model is not None,
        "gan_model_loaded": gan_model_loaded,
        "energy_model_loaded": energy_model_loaded,
        "diffusion_model_loaded": diffusion_model_loaded,
        "energy_model_path": (
            str(energy_model_path)
            if energy_model_path is not None
            else None
        ),
        "diffusion_model_path": (
            str(diffusion_model_path)
            if diffusion_model_path is not None
            else None
        ),
    }


# ---------------------------------------------------------
# Assignment 1 endpoints
# ---------------------------------------------------------

@app.post("/generate")
def generate_text(request: TextGenerationRequest):
    generated_text = bigram_model.generate_text(
        request.start_word,
        request.length,
    )

    return {
        "generated_text": generated_text,
    }


@app.post("/embeddings")
def get_embeddings(request: EmbeddingRequest):
    word = request.query_word.strip()

    if not word:
        raise HTTPException(
            status_code=400,
            detail="query_word cannot be empty",
        )

    spacy_model = get_spacy_model()
    doc = spacy_model(word)

    if len(doc) != 1:
        raise HTTPException(
            status_code=400,
            detail="Please provide one word only",
        )

    token = doc[0]

    if not token.has_vector:
        raise HTTPException(
            status_code=404,
            detail=f"No embedding found for word: {word}",
        )

    return {
        "word": token.text,
        "dimension": len(token.vector),
        "embedding": token.vector.tolist(),
    }


# ---------------------------------------------------------
# Assignment 2 endpoint
# ---------------------------------------------------------

@app.post("/predict")
async def predict_image(
    file: UploadFile = File(...),
):
    """
    Predict the CIFAR-10 class of an uploaded image.
    """

    if cnn_model is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "CIFAR-10 CNN model file "
                "app/cifar10_cnn.pth was not found."
            ),
        )

    image_bytes = await file.read()

    try:
        image = Image.open(
            io.BytesIO(image_bytes)
        ).convert("RGB")

    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail="Invalid image file.",
        ) from exc

    input_tensor = (
        image_transform(image)
        .unsqueeze(0)
        .to(device)
    )

    with torch.no_grad():
        outputs = cnn_model(input_tensor)
        probabilities = F.softmax(outputs, dim=1)

        confidence, predicted_class = torch.max(
            probabilities,
            dim=1,
        )

    class_index = predicted_class.item()
    class_name = CLASS_NAMES[class_index]

    return {
        "predicted_class": class_name,
        "class_index": class_index,
        "confidence": round(
            confidence.item(),
            4,
        ),
    }


# ---------------------------------------------------------
# Assignment 3 GAN endpoints
# ---------------------------------------------------------

@app.get("/generate_gan_image")
def generate_gan_image():
    """
    Generate one MNIST-like handwritten digit image.
    """

    image = generate_single_image(
        model=gan_model,
        device=device,
        latent_dim=100,
    )

    image_bytes = pil_image_to_bytes(image)

    return StreamingResponse(
        image_bytes,
        media_type="image/png",
    )


@app.get("/generate_gan_grid")
def generate_gan_grid(
    num_samples: int = 10,
):
    """
    Generate a grid of MNIST-like GAN images.
    """

    if num_samples < 1 or num_samples > 25:
        raise HTTPException(
            status_code=400,
            detail=(
                "num_samples must be between 1 and 25."
            ),
        )

    image = generate_samples(
        model=gan_model,
        device=device,
        num_samples=num_samples,
        latent_dim=100,
    )

    image_bytes = pil_image_to_bytes(image)

    return StreamingResponse(
        image_bytes,
        media_type="image/png",
    )


# ---------------------------------------------------------
# Assignment 4 Energy-Based Model endpoint
# ---------------------------------------------------------

@app.get("/generate_energy_image")
def generate_energy_image(
    num_samples: int = 4,
    sampling_steps: int = 200,
    step_size: float = 10.0,
    noise_scale: float = 0.005,
    gradient_clip: float = 0.03,
    seed: int = 42,
):
    """
    Generate CIFAR-10-like images using an Energy-Based Model.

    Images begin as random noise and are repeatedly updated toward
    lower model energy using gradients with respect to the input images.
    """

    if not energy_model_loaded:
        raise HTTPException(
            status_code=503,
            detail=(
                "The Energy-Based Model checkpoint "
                "was not found."
            ),
        )

    if num_samples < 1 or num_samples > 10:
        raise HTTPException(
            status_code=400,
            detail=(
                "num_samples must be between 1 and 10."
            ),
        )

    if sampling_steps < 1 or sampling_steps > 300:
        raise HTTPException(
            status_code=400,
            detail=(
                "sampling_steps must be between 1 and 300."
            ),
        )

    if step_size <= 0 or step_size > 20:
        raise HTTPException(
            status_code=400,
            detail=(
                "step_size must be greater than 0 "
                "and no more than 20."
            ),
        )

    if noise_scale < 0 or noise_scale > 0.1:
        raise HTTPException(
            status_code=400,
            detail=(
                "noise_scale must be between 0 and 0.1."
            ),
        )

    if gradient_clip <= 0 or gradient_clip > 1:
        raise HTTPException(
            status_code=400,
            detail=(
                "gradient_clip must be greater than 0 "
                "and no more than 1."
            ),
        )

    image = generate_energy_samples(
        model=energy_model,
        device=device,
        num_samples=num_samples,
        sampling_steps=sampling_steps,
        step_size=step_size,
        noise_scale=noise_scale,
        gradient_clip=gradient_clip,
        seed=seed,
    )

    image_bytes = pil_image_to_bytes(image)

    return StreamingResponse(
        image_bytes,
        media_type="image/png",
    )


# ---------------------------------------------------------
# Assignment 4 Diffusion Model endpoint
# ---------------------------------------------------------

@app.get("/generate_diffusion_image")
def generate_diffusion_image(
    num_samples: int = 4,
    diffusion_steps: int = 100,
    seed: int = 42,
):
    """
    Generate CIFAR-10-like images using reverse diffusion.

    The deployed model was trained using 100 diffusion steps.
    """

    if not diffusion_model_loaded:
        raise HTTPException(
            status_code=503,
            detail=(
                "The Diffusion Model checkpoint "
                "was not found."
            ),
        )

    if num_samples < 1 or num_samples > 10:
        raise HTTPException(
            status_code=400,
            detail=(
                "num_samples must be between 1 and 10."
            ),
        )

    if diffusion_steps < 2 or diffusion_steps > 200:
        raise HTTPException(
            status_code=400,
            detail=(
                "diffusion_steps must be between 2 and 200."
            ),
        )

    image = generate_diffusion_samples(
        model=diffusion_model,
        device=device,
        num_samples=num_samples,
        diffusion_steps=diffusion_steps,
        beta_start=0.0001,
        beta_end=0.02,
        seed=seed,
    )

    image_bytes = pil_image_to_bytes(image)

    return StreamingResponse(
        image_bytes,
        media_type="image/png",
    )