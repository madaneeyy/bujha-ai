# Backend image for Bujha AI / Smart Research Dashboard (FastAPI).
#
# Works on Hugging Face Spaces (Docker SDK, port 7860, runs as UID 1000),
# Render (Docker runtime, sets $PORT) and plain `docker run`.
#
#   docker build -t bujha-backend .
#   docker run --env-file .env -p 7860:7860 bujha-backend

FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    # Limit glibc malloc arenas: keeps memory from ballooning under many
    # request threads (the cause of out-of-memory restarts on small hosts).
    MALLOC_ARENA_MAX=2 \
    # Free, in-process embeddings; the model is baked into the image below.
    EMBEDDING_MODE=fastembed \
    FASTEMBED_CACHE_PATH=/app/.cache/fastembed \
    HF_HOME=/app/.cache/huggingface \
    PORT=7860

# Hugging Face Spaces runs containers as UID 1000.
RUN useradd --create-home --uid 1000 app

WORKDIR /app

COPY backend/requirements.txt backend/requirements.txt
RUN pip install -r backend/requirements.txt

# Download the embedding model at build time so the server never has to
# fetch it at runtime (faster wake-up, no network dependency on first use).
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('sentence-transformers/all-MiniLM-L6-v2', cache_dir='/app/.cache/fastembed')"

COPY backend backend
COPY src src

# The GitHub content cache and model caches must be writable by UID 1000.
RUN chown -R app:app /app
USER app

EXPOSE 7860

CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
