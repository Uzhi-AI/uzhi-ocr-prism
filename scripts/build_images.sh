#!/usr/bin/env bash
set -euo pipefail

# One-command multi-arch Docker image builder & offline tarball exporter for Uzhi-OCR Prism 3.2.
#
# Supports:
#   --arch amd64|arm64|multi     Target architecture (default: host arch)
#   --target serve|nvidia|ascend|all  Image target(s) to build (default: serve)
#   --tag <version>              Image tag prefix (default: 3.2)
#   --registry <prefix>          Optional registry/org prefix (e.g. registry.example.com/uzhi)
#   --pip-index-url <url>        Optional PyPI mirror URL for Dockerfile.serve
#   --serve-base <image>         Override python:3.11-slim-bookworm base image
#   --nvidia-base <image>        Override vllm/vllm-openai:v0.11.2 base image
#   --ascend-base <image>        Override quay.io/ascend/vllm-ascend:v0.23.0 base image
#   --network <mode>             Optional Docker build network mode (e.g. host)
#   --export-tar <dir>           Export built images as air-gapped .tar.gz archives into <dir>
#   --push                       Push multi-arch manifest (requires --registry & buildx)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

HOST_ARCH_RAW="$(uname -m)"
case "${HOST_ARCH_RAW}" in
  x86_64|amd64) DEFAULT_ARCH="amd64" ;;
  aarch64|arm64) DEFAULT_ARCH="arm64" ;;
  *) DEFAULT_ARCH="amd64" ;;
esac

ARCH="${DEFAULT_ARCH}"
TARGET="serve"
TAG="3.2"
REGISTRY=""
PIP_INDEX_URL="${PIP_INDEX_URL:-}"
SERVE_BASE="${UZHI_OCR_SERVE_BASE_IMAGE:-python:3.11-slim-bookworm}"
NVIDIA_BASE="${UZHI_OCR_VLLM_BASE_IMAGE:-vllm/vllm-openai:v0.11.2}"
ASCEND_BASE="${UZHI_OCR_ASCEND_BASE_IMAGE:-quay.io/ascend/vllm-ascend:v0.23.0}"
DOCKER_NETWORK=""
EXPORT_TAR_DIR=""
PUSH_FLAG=0

usage() {
  sed -n '4,16p' "${BASH_SOURCE[0]}"
  exit 0
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --arch) ARCH="$2"; shift 2 ;;
    --target) TARGET="$2"; shift 2 ;;
    --tag) TAG="$2"; shift 2 ;;
    --registry) REGISTRY="${2%/}/"; shift 2 ;;
    --pip-index-url) PIP_INDEX_URL="$2"; shift 2 ;;
    --serve-base) SERVE_BASE="$2"; shift 2 ;;
    --nvidia-base) NVIDIA_BASE="$2"; shift 2 ;;
    --ascend-base) ASCEND_BASE="$2"; shift 2 ;;
    --network) DOCKER_NETWORK="$2"; shift 2 ;;
    --export-tar) EXPORT_TAR_DIR="$2"; shift 2 ;;
    --push) PUSH_FLAG=1; shift ;;
    -h|--help) usage ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

case "${ARCH}" in
  amd64|arm64|multi) ;;
  *) echo "Invalid --arch=${ARCH}; expected amd64, arm64, or multi" >&2; exit 2 ;;
esac

case "${TARGET}" in
  serve|nvidia|ascend|all) ;;
  *) echo "Invalid --target=${TARGET}; expected serve, nvidia, ascend, or all" >&2; exit 2 ;;
esac

BUILT_IMAGES=()

build_one() {
  local name="$1"
  local dockerfile="$2"
  local platform="$3"
  shift 3
  local full_tag="${REGISTRY}${name}"
  echo "[build_images] Building ${full_tag} (${platform}) from ${dockerfile}..."
  if [[ "${platform}" == *","* ]]; then
    local extra=(--platform "${platform}")
    if [[ -n "${DOCKER_NETWORK}" ]]; then
      extra+=(--network "${DOCKER_NETWORK}")
    fi
    if [[ "${PUSH_FLAG}" == "1" ]]; then
      extra+=(--push)
    fi
    docker buildx build "${extra[@]}" -f "${REPO_ROOT}/${dockerfile}" -t "${full_tag}" "$@" "${REPO_ROOT}"
  else
    local extra=(--platform "${platform}")
    if [[ -n "${DOCKER_NETWORK}" ]]; then
      extra+=(--network "${DOCKER_NETWORK}")
    fi
    docker build "${extra[@]}" -f "${REPO_ROOT}/${dockerfile}" -t "${full_tag}" "$@" "${REPO_ROOT}"
    BUILT_IMAGES+=("${full_tag}")
  fi
}

if [[ "${TARGET}" == "serve" || "${TARGET}" == "all" ]]; then
  SERVE_ARGS=(--build-arg "BASE_IMAGE=${SERVE_BASE}")
  if [[ -n "${PIP_INDEX_URL}" ]]; then
    SERVE_ARGS+=(--build-arg "PIP_INDEX_URL=${PIP_INDEX_URL}")
  fi
  if [[ "${ARCH}" == "multi" ]]; then
    build_one "uzhi-ocr-prism-serve:${TAG}" "docker/Dockerfile.serve" "linux/amd64,linux/arm64" "${SERVE_ARGS[@]}"
  else
    build_one "uzhi-ocr-prism-serve:${TAG}-${ARCH}" "docker/Dockerfile.serve" "linux/${ARCH}" "${SERVE_ARGS[@]}"
  fi
fi

if [[ "${TARGET}" == "nvidia" || "${TARGET}" == "all" ]]; then
  if [[ "${ARCH}" == "arm64" ]]; then
    echo "[build_images] Skipping nvidia target on --arch arm64 (use --arch amd64 or --arch multi)."
  else
    build_one "uzhi-ocr-prism-vllm-nvidia:${TAG}-amd64" "docker/Dockerfile.vllm-nvidia" "linux/amd64" \
      --build-arg "BASE_IMAGE=${NVIDIA_BASE}"
  fi
fi

if [[ "${TARGET}" == "ascend" || "${TARGET}" == "all" ]]; then
  if [[ "${ARCH}" == "amd64" ]]; then
    echo "[build_images] Skipping ascend target on --arch amd64 (use --arch arm64 or --arch multi)."
  else
    build_one "uzhi-ocr-prism-vllm-ascend:${TAG}-arm64" "docker/Dockerfile.vllm-ascend" "linux/arm64" \
      --build-arg "BASE_IMAGE=${ASCEND_BASE}"
  fi
fi

if [[ -n "${EXPORT_TAR_DIR}" && "${#BUILT_IMAGES[@]}" -gt 0 ]]; then
  mkdir -p "${EXPORT_TAR_DIR}"
  for img in "${BUILT_IMAGES[@]}"; do
    safe_name="$(echo "${img}" | tr '/:' '__')"
    tar_path="${EXPORT_TAR_DIR}/${safe_name}.tar.gz"
    echo "[build_images] Exporting ${img} -> ${tar_path} ..."
    docker save "${img}" | gzip -1 > "${tar_path}"
    sha256sum "${tar_path}" > "${tar_path}.sha256"
  done
fi

echo "[build_images] Done."
