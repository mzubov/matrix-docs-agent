#!/usr/bin/env bash
# Download the prebuilt Chroma index from the project's GitHub Release, verify its
# checksum, and unpack it into data/index — skipping the slow local embedding build.
#
# The index is only valid with the exact embedding model that built it; the asset
# name pins both the spec version and the model, so a mismatched EMBEDDING_MODEL in
# your .env simply won't find an asset. Query-time embedding still needs Ollama with
# that model pulled (./scripts/setup-models.sh).
#
# Usage:  ./scripts/download-index.sh [--force]
set -euo pipefail

cd "$(dirname "$0")/.."

REPO="mzubov/matrix-docs-agent"

[ -f .env ] && set -a && . ./.env && set +a
EMBEDDING_MODEL="${EMBEDDING_MODEL:-embeddinggemma}"
SPEC_VERSION="$(sed -n 's/^[[:space:]]*git_ref:[[:space:]]*//p' data/sources.yaml)"

TAG="index-${SPEC_VERSION}"
ASSET="matrix-spec-${SPEC_VERSION}-${EMBEDDING_MODEL}.tar.gz"
URL="https://github.com/${REPO}/releases/download/${TAG}/${ASSET}"

if [ -f data/index/chroma.sqlite3 ] && [ "${1:-}" != "--force" ]; then
    echo "data/index already contains an index — re-run with --force to replace it." >&2
    exit 1
fi

workdir="$(mktemp -d)"
trap 'rm -rf "$workdir"' EXIT

echo "Downloading ${URL}"
curl -fL --retry 3 -o "${workdir}/${ASSET}" "$URL" || {
    echo "Download failed — no published index for spec ${SPEC_VERSION} + model ${EMBEDDING_MODEL}?" >&2
    echo "Fall back to building locally: uv run python -m ingestion fetch && uv run python -m ingestion build" >&2
    exit 1
}
curl -fL --retry 3 -o "${workdir}/${ASSET}.sha256" "${URL}.sha256"

echo "Verifying checksum"
(cd "$workdir" && sha256sum -c "${ASSET}.sha256")

echo "Unpacking into data/index"
tar -xzf "${workdir}/${ASSET}" -C data

echo "Done. Index ready at data/index (spec ${SPEC_VERSION}, model ${EMBEDDING_MODEL})."
