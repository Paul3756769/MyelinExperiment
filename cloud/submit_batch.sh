#!/usr/bin/env bash
set -euo pipefail

# Submit a Spot Google Cloud Batch job to run the myelin NMR pipeline.
# Prerequisites (not enabled automatically by this script):
#   - Billing enabled on PROJECT_ID
#   - APIs enabled: batch.googleapis.com, cloudbuild.googleapis.com,
#     artifactregistry.googleapis.com, storage.googleapis.com, logging.googleapis.com
#   - Existing GCS bucket gs://${BUCKET} (same region as REGION recommended)
#
# Required env vars:
#   PROJECT_ID   Google Cloud project ID
#   BUCKET       GCS bucket name (without gs:// prefix)
#
# Optional env vars:
#   REGION        (default: europe-west4)
#   REPO          (default: myelin-nmr)
#   PROFILE       (default: cluster_prod)
#   MACHINE_TYPE  (default: c2d-highcpu-16)
#   JOB_ID        (default: myelin-nmr-<profile>-<timestamp>)
#   RUN_PREFIX    (default: runs/<JOB_ID>)

: "${PROJECT_ID:?Set PROJECT_ID to your Google Cloud project ID}"
: "${BUCKET:?Set BUCKET to your GCS bucket name (without gs://)}"

REGION="${REGION:-europe-west4}"
REPO="${REPO:-myelin-nmr}"
PROFILE="${PROFILE:-cluster_prod}"
MACHINE_TYPE="${MACHINE_TYPE:-c2d-highcpu-16}"
TIMESTAMP="$(date -u +%Y%m%d-%H%M%S)"
JOB_ID="${JOB_ID:-myelin-nmr-${PROFILE//_/-}-${TIMESTAMP}}"
RUN_PREFIX="${RUN_PREFIX:-runs/${JOB_ID}}"

# Map common machine types to (cpuMilli, memoryMib, numThreads).
# Leaves ~10-15% RAM headroom for the COS host and Cloud Batch agent.
case "${MACHINE_TYPE}" in
  c2d-highcpu-8)  VCPUS=8;  MEM_MIB=14336 ;;
  c2d-highcpu-16) VCPUS=16; MEM_MIB=28672 ;;
  c2d-highcpu-32) VCPUS=32; MEM_MIB=57344 ;;
  c2d-highcpu-56) VCPUS=56; MEM_MIB=102400 ;;
  c2d-standard-8)  VCPUS=8;  MEM_MIB=28672 ;;
  c2d-standard-16) VCPUS=16; MEM_MIB=57344 ;;
  c2d-standard-32) VCPUS=32; MEM_MIB=114688 ;;
  n2d-highcpu-8)  VCPUS=8;  MEM_MIB=7168 ;;
  n2d-highcpu-16) VCPUS=16; MEM_MIB=14336 ;;
  n2d-highcpu-32) VCPUS=32; MEM_MIB=28672 ;;
  *)
    echo "Unsupported MACHINE_TYPE '${MACHINE_TYPE}' in helper mapping." >&2
    echo "Add it to the case table in cloud/submit_batch.sh or pick a c2d-*/n2d-* preset." >&2
    exit 1
    ;;
esac
CPU_MILLI=$(( VCPUS * 1000 ))

# Optional billing-project flag for token-based auth environments
BILLING_ARGS=()
if [[ -n "${CLOUDSDK_AUTH_ACCESS_TOKEN:-}${CLOUDSDK_AUTH_ACCESS_TOKEN_FILE:-}" ]]; then
  BILLING_ARGS=(--billing-project="${PROJECT_ID}")
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
TMPL_FILE="${SCRIPT_DIR}/batch_job.json.tmpl"
RENDERED_FILE="/tmp/batch_job.json"
IMAGE_URI="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO}/myelin-nmr:${TIMESTAMP}"

echo "=== Myelin NMR Spot Cloud Batch Submission ==="
echo "  Project:      ${PROJECT_ID}"
echo "  Region:       ${REGION}"
echo "  Machine:      ${MACHINE_TYPE} (${VCPUS} vCPUs, ${MEM_MIB} MiB, SPOT)"
echo "  Profile:      ${PROFILE}"
echo "  Image:        ${IMAGE_URI}"
echo "  Output GCS:   gs://${BUCKET}/${RUN_PREFIX}/"
echo "  Job ID:       ${JOB_ID}"
echo ""
echo "Note: Ensure billing and these APIs are already enabled on ${PROJECT_ID}:"
echo "  batch.googleapis.com, cloudbuild.googleapis.com, artifactregistry.googleapis.com,"
echo "  storage.googleapis.com, logging.googleapis.com"
echo ""

export CLOUDSDK_CORE_INTERACTIVE_UX_STYLE=OFF

if ! gcloud artifacts repositories describe "${REPO}" \
  --location="${REGION}" \
  --project="${PROJECT_ID}" \
  "${BILLING_ARGS[@]}" \
  --format="value(name)" \
  --quiet >/dev/null 2>&1; then
  echo "Creating Artifact Registry Docker repository '${REPO}' in ${REGION}..."
  gcloud artifacts repositories create "${REPO}" \
    --location="${REGION}" \
    --repository-format=docker \
    --project="${PROJECT_ID}" \
    "${BILLING_ARGS[@]}" \
    --quiet
fi

echo "Building and pushing container image via Cloud Build..."
gcloud builds submit "${REPO_ROOT}" \
  --tag="${IMAGE_URI}" \
  --region="${REGION}" \
  --project="${PROJECT_ID}" \
  "${BILLING_ARGS[@]}" \
  --quiet

echo "Rendering Batch job config to ${RENDERED_FILE}..."
sed \
  -e "s|__IMAGE_URI__|${IMAGE_URI}|g" \
  -e "s|__BUCKET__|${BUCKET}|g" \
  -e "s|__RUN_PREFIX__|${RUN_PREFIX}|g" \
  -e "s|__PROFILE__|${PROFILE}|g" \
  -e "s|__MACHINE_TYPE__|${MACHINE_TYPE}|g" \
  -e "s|__CPU_MILLI__|${CPU_MILLI}|g" \
  -e "s|__MEM_MIB__|${MEM_MIB}|g" \
  -e "s|__NUM_THREADS__|${VCPUS}|g" \
  "${TMPL_FILE}" > "${RENDERED_FILE}"

echo "Submitting Spot Cloud Batch job '${JOB_ID}'..."
gcloud batch jobs submit "${JOB_ID}" \
  --location="${REGION}" \
  --project="${PROJECT_ID}" \
  "${BILLING_ARGS[@]}" \
  --config="${RENDERED_FILE}" \
  --quiet

echo ""
echo "Job submitted. Useful follow-up commands:"
echo "  Status:   gcloud batch jobs describe ${JOB_ID} --location=${REGION} --project=${PROJECT_ID} --format=\"json(status)\" --quiet"
echo "  Download: gcloud storage cp -r gs://${BUCKET}/${RUN_PREFIX}/ ./cloud_output/${JOB_ID}/ --project=${PROJECT_ID} --quiet"
