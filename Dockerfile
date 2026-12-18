# Backend image: FastAPI service + the CNN/MMseqs2/BLAST pipeline.
# Build:  docker build -t edna-api .
# Run:    docker run -p 8000:8000 edna-api
FROM python:3.12-slim

# Alignment tools used by the BLASTn verification step and the two baselines.
# gcc + libc6-dev: dnaio (needed by cutadapt) has no prebuilt Linux ARM wheel and compiles from source.
RUN apt-get update \
 && apt-get install -y --no-install-recommends ncbi-blast+ mmseqs2 gcc libc6-dev \
 && rm -rf /var/lib/apt/lists/*

# uv installs the exact versions pinned in uv.lock.
COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy

WORKDIR /app
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src ./src
COPY shared_data ./shared_data

ENV PATH="/app/.venv/bin:$PATH" \
    SPECIES_INFO_MODE=live_first
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/api/health')"
CMD ["uvicorn", "src.api.server:app", "--host", "0.0.0.0", "--port", "8000"]
