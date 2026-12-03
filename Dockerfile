FROM python:3.12-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

# Run as an unprivileged user.
RUN useradd -m -u 1000 user
WORKDIR /app

COPY pyproject.toml README.md ./
COPY workstation ./workstation
RUN pip install --no-cache-dir ".[ui]"

COPY app.py ./
COPY sample_workspace ./sample_workspace
COPY evals ./evals
RUN chown -R user:user /app

USER user
ENV HOME=/home/user \
    HOST=0.0.0.0 \
    PORT=7860 \
    WS_WORKSPACE_DIR=/home/user/data/workspace \
    WS_CHROMA_DIR=/home/user/data/chroma \
    GRADIO_ANALYTICS_ENABLED=False \
    ANONYMIZED_TELEMETRY=False

# Bake ChromaDB's local embedding model into the image so the first request is fast.
RUN python -c "from chromadb.utils.embedding_functions import DefaultEmbeddingFunction as E; E()(['warm up'])"
# Pre-build the sample workspace and its ChromaDB index so the first question on a cold start is fast.
RUN python -m workstation seed && python -m workstation ingest

EXPOSE 7860
CMD ["python", "app.py"]
