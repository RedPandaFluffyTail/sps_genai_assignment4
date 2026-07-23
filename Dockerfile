FROM python:3.12-slim-bookworm

WORKDIR /code

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        curl \
        ca-certificates \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

ADD https://astral.sh/uv/install.sh /uv-installer.sh

RUN sh /uv-installer.sh \
    && rm /uv-installer.sh

ENV PATH="/root/.local/bin:$PATH"
ENV UV_LINK_MODE=copy

COPY pyproject.toml uv.lock /code/

RUN uv sync \
    --frozen \
    --no-dev \
    --no-install-project

COPY main.py /code/
COPY app /code/app
COPY helper_lib /code/helper_lib

RUN mkdir -p /code/checkpoints

COPY checkpoints/energy_model.pth \
     checkpoints/diffusion_model.pth \
     /code/checkpoints/

EXPOSE 8000

CMD ["uv", "run", "--no-sync", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]