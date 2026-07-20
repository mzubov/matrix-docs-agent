#!/usr/bin/env bash
# Publish the built Chroma index as a GitHub Release asset so anyone checking out
# the project can download it instead of re-running the slow local embedding build.
#
# Requires the `gh` CLI authenticated with push access to the repo.
# Re-run after every index rebuild; it replaces the assets on the same release.
#
# Usage:  ./scripts/publish-index.sh
set -euo pipefail

cd "$(dirname "$0")/.."

# The index is only valid with the exact embedding model that built it,
# so the artifact name pins both the spec version and the model.
[ -f .env ] && set -a && . ./.env && set +a
EMBEDDING_MODEL="${EMBEDDING_MODEL:-embeddinggemma}"
SPEC_VERSION="$(sed -n 's/^[[:space:]]*git_ref:[[:space:]]*//p' data/sources.yaml)"

TAG="index-${SPEC_VERSION}"
ASSET="matrix-spec-${SPEC_VERSION}-${EMBEDDING_MODEL}.tar.gz"

if ! command -v gh >/dev/null; then
    echo "The 'gh' CLI is required (https://cli.github.com) and must be authenticated: gh auth login" >&2
    exit 1
fi

if [ ! -f data/index/chroma.sqlite3 ]; then
    echo "No index found at data/index — run 'uv run python -m ingestion build' first." >&2
    exit 1
fi

workdir="$(mktemp -d)"
trap 'rm -rf "$workdir"' EXIT

echo "Packing data/index -> ${ASSET}"
tar -czf "${workdir}/${ASSET}" -C data index
(cd "$workdir" && sha256sum "$ASSET" > "${ASSET}.sha256")

if gh release view "$TAG" >/dev/null 2>&1; then
    echo "Updating existing release ${TAG}"
    gh release upload "$TAG" "${workdir}/${ASSET}" "${workdir}/${ASSET}.sha256" --clobber
else
    echo "Creating release ${TAG}"
    gh release create "$TAG" "${workdir}/${ASSET}" "${workdir}/${ASSET}.sha256" \
        --title "Prebuilt index ${SPEC_VERSION} (${EMBEDDING_MODEL})" \
        --notes "Prebuilt ChromaDB index for the Matrix spec ${SPEC_VERSION}, embedded with ${EMBEDDING_MODEL}. Download with \`./scripts/download-index.sh\`."
fi

echo "Published ${ASSET} to release ${TAG}."
