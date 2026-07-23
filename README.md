# SPS GenAI Assignment 4: Advanced Image Generation

This repository contains the implementation for Assignment 4. It extends the FastAPI application from previous assignments by adding two CIFAR-10 image generators:

1. An Energy-Based Model using Langevin dynamics
2. A Diffusion Model using iterative reverse diffusion

The project supports local GPU training and CPU-based Docker inference.

## Assignment Requirements

The implementation includes:

- An Energy-Based Model trained on CIFAR-10
- A Diffusion Model trained on CIFAR-10
- FastAPI endpoints for running image generation
- Pretrained model checkpoints
- A Docker deployment that runs on a CPU-only machine
- Previous Assignment 1–3 functionality retained

## Project Structure

```text
.
├── app/
│   ├── bigram_model.py
│   ├── cifar10_cnn.pth
│   └── gan_generator.pth
├── checkpoints/
│   ├── energy_model.pth
│   └── diffusion_model.pth
├── helper_lib/
│   ├── checkpoints.py
│   ├── data_loader.py
│   ├── evaluator.py
│   ├── generator.py
│   ├── model.py
│   ├── trainer.py
│   └── utils.py
├── Dockerfile
├── main.py
├── pyproject.toml
├── train_assignment4.py
└── uv.lock
```

## Models

### Energy-Based Model

The Energy-Based Model receives a CIFAR-10 image with shape:

```text
(batch_size, 3, 32, 32)
```

It outputs one scalar energy value for each image.

Real CIFAR-10 images are trained to receive lower energy values than negative samples. Negative samples are generated using Langevin dynamics by computing gradients with respect to the input images.

The implementation also uses:

- A persistent replay buffer
- Random sample reinitialization
- Gradient clipping
- Energy regularization
- Langevin sampling

The deployed EBM checkpoint was selected based on actual generation quality after training on a 5,000-image CIFAR-10 subset for 3 epochs.

### Diffusion Model

The Diffusion Model is a lightweight U-Net-style network with:

- Sinusoidal timestep embeddings
- Residual convolution blocks
- Downsampling and upsampling layers
- Skip connections
- Noise prediction training objective

The model was trained on the complete CIFAR-10 training dataset for 10 epochs using 100 diffusion steps.

During generation, the API starts from Gaussian noise and performs iterative reverse diffusion.

## Training Environment

The models were trained locally with:

```text
GPU: NVIDIA GeForce RTX 4060 Laptop GPU
PyTorch: 2.7.1+cu126
CUDA runtime: 12.6
```

GPU training is optional. The training script automatically uses CUDA when available and otherwise falls back to CPU.

## Install Dependencies

This project uses `uv`.

```bash
uv sync
```

## Train the Models

### Quick Smoke Test

Use a small subset to verify that the training pipeline works:

```bash
uv run python train_assignment4.py \
  --model both \
  --epochs 1 \
  --batch-size 32 \
  --subset-size 64 \
  --smoke-test
```

### Train the Diffusion Model

```bash
uv run python train_assignment4.py \
  --model diffusion \
  --epochs 10 \
  --batch-size 64
```

### Train the Energy-Based Model

```bash
uv run python train_assignment4.py \
  --model energy \
  --epochs 3 \
  --batch-size 64 \
  --subset-size 5000
```

The final model files are saved as:

```text
checkpoints/energy_model.pth
checkpoints/diffusion_model.pth
```

## Run the API Locally

```bash
uv run uvicorn main:app --host 127.0.0.1 --port 8000
```

Open the interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

## Assignment 4 API Endpoints

### Health Check

```http
GET /health
```

Confirms that the API and model checkpoints loaded successfully.

Example response:

```json
{
  "status": "ok",
  "device": "cuda",
  "energy_model_loaded": true,
  "diffusion_model_loaded": true
}
```

### Generate Energy-Based Model Images

```http
GET /generate_energy_image
```

Default parameters:

```text
num_samples = 4
sampling_steps = 200
step_size = 10.0
noise_scale = 0.005
gradient_clip = 0.03
seed = 42
```

The endpoint starts with random images and repeatedly modifies the input tensors in the direction of lower model energy.

It returns a PNG image grid.

### Generate Diffusion Model Images

```http
GET /generate_diffusion_image
```

Default parameters:

```text
num_samples = 4
diffusion_steps = 100
seed = 42
```

The endpoint performs reverse diffusion and returns a PNG image grid.

## Previous Assignment Endpoints

The API also retains the earlier endpoints:

```text
POST /generate
POST /embeddings
POST /predict
GET  /generate_gan_image
GET  /generate_gan_grid
```

The legacy embeddings endpoint requires the `en_core_web_lg` spaCy model when used.

## Docker Deployment

Build the image:

```bash
docker build -t sps-genai-assignment4 .
```

Run the container:

```bash
docker run --rm -p 8000:8000 sps-genai-assignment4
```

Open:

```text
http://127.0.0.1:8000/docs
```

The Docker image uses CPU-based PyTorch so it can run on an instructor machine without an NVIDIA GPU.

A successful Docker health response should contain:

```json
{
  "status": "ok",
  "device": "cpu",
  "cuda_available": false,
  "energy_model_loaded": true,
  "diffusion_model_loaded": true,
  "energy_model_path": "/code/checkpoints/energy_model.pth",
  "diffusion_model_path": "/code/checkpoints/diffusion_model.pth"
}
```

## Docker-Tested Endpoints

The following endpoints were successfully tested inside the final Docker container:

```text
GET /health
GET /generate_energy_image
GET /generate_diffusion_image
```

Each generation endpoint returned:

```text
HTTP 200
Content-Type: image/png
```

## Repository

```text
https://github.com/RedPandaFluffyTail/sps_genai_assignment4
```