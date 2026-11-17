#!/usr/bin/env bash
# Build the serving image from this commit, push it to Artifact Registry, deploy it to Cloud Run.
#
#   scripts/deploy_cloudrun.sh
#
# Needs: a clean tree, `dvc pull` done (models/ is copied into the image), Docker running,
# gcloud signed in with the project set, the `airfoil` repository in Artifact Registry.
set -euo pipefail

REGION=us-west1
SERVICE=airfoil-surrogate
PROJECT=$(gcloud config get-value project)
COMMIT=$(git rev-parse --short HEAD)
IMAGE=$REGION-docker.pkg.dev/$PROJECT/airfoil/$SERVICE:$COMMIT

# The image is tagged with the commit, so it has to BE the commit (the git_dirty rule, as in MLflow).
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
    echo "uncommitted changes: commit first, or the image is not $COMMIT" >&2
    exit 1
fi

docker build -t "$IMAGE" \
    --build-arg GIT_COMMIT="$COMMIT" \
    --build-arg MODELS_MD5="$(grep -m1 md5 models.dvc | awk '{print $NF}')" .
docker push "$IMAGE"

# One instance at most, asleep when idle; the port the image listens on; the /polar limit.
# --no-invoker-iam-check makes it public without granting access to allUsers, which the
# organization's default policy may block.
gcloud run deploy "$SERVICE" --image "$IMAGE" --region "$REGION" \
    --port 8000 --cpu 2 --memory 1Gi \
    --max-instances 1 --concurrency 20 \
    --set-env-vars AIRFOIL_RATE_LIMIT=60 \
    --no-invoker-iam-check

gcloud run services describe "$SERVICE" --region "$REGION" --format 'value(status.url)'