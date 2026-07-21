#!/usr/bin/env bash
# Download the open-source models into the Ollama volume.
#
# Run once after the first `docker compose up -d ollama` (and again only if you
# change GENERATION_MODEL / EMBEDDING_MODEL). Weights are stored in the persistent
# `ollama-data` volume — they are never committed to Git or baked into an image.
#
# Usage:  ./scripts/setup-models.sh
set -euo pipefail

# Load model names from .env if present, otherwise fall back to the defaults.
if [ -f .env ]; then
    set -a
    # shellcheck disable=SC1091
    . ./.env
    set +a
fi
GENERATION_MODEL="${GENERATION_MODEL:-granite3.1-moe:1b}"
EMBEDDING_MODEL="${EMBEDDING_MODEL:-embeddinggemma}"

docker compose up -d ollama

echo "Pulling generation model: ${GENERATION_MODEL}"
docker compose exec ollama ollama pull "${GENERATION_MODEL}"

echo "Pulling embedding model: ${EMBEDDING_MODEL}"
docker compose exec ollama ollama pull "${EMBEDDING_MODEL}"

docker compose exec ollama ollama ls
