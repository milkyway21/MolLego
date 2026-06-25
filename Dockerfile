FROM pytorch/pytorch:2.1.0-cuda12.1-cudnn8-runtime

# Install system deps and RDKit via conda (more reliable than pip for RDKit in Docker)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential git \
    && conda install -y -c conda-forge rdkit \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python deps first (layer caching)
COPY pyproject.toml setup.py ./
COPY molego/ molego/
COPY scripts/ scripts/
COPY web/ web/

RUN pip install --no-cache-dir -e ".[web]" \
    && pip install --no-cache-dir rdkit 2>/dev/null || true

EXPOSE 8080

CMD ["python", "-m", "uvicorn", "web.server:app", "--host", "0.0.0.0", "--port", "8080"]
