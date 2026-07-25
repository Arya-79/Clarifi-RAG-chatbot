#!/usr/bin/env bash
# Build the image, push it to ECR, and roll the ECS service.
#
# The image is tagged with the git SHA as well as `latest` so a bad deploy
# can be rolled back to an exact commit rather than to "whatever latest
# pointed at yesterday".
set -euo pipefail

AWS_REGION="${AWS_REGION:-ap-south-1}"
ECR_REPO="${ECR_REPO:-rag-chatbot}"
ECS_CLUSTER="${ECS_CLUSTER:-rag-cluster}"
ECS_SERVICE="${ECS_SERVICE:-rag-chatbot-service}"

ACCOUNT_ID="$(aws sts get-caller-identity --query Account --output text)"
REGISTRY="${ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com"
SHA="$(git rev-parse --short HEAD)"

echo "→ authenticating to ECR (${REGISTRY})"
aws ecr describe-repositories --repository-names "$ECR_REPO" --region "$AWS_REGION" >/dev/null 2>&1 \
  || aws ecr create-repository --repository-name "$ECR_REPO" --region "$AWS_REGION" >/dev/null

aws ecr get-login-password --region "$AWS_REGION" \
  | docker login --username AWS --password-stdin "$REGISTRY"

echo "→ building ${ECR_REPO}:${SHA}"
docker build -t "${ECR_REPO}:${SHA}" .
docker tag "${ECR_REPO}:${SHA}" "${REGISTRY}/${ECR_REPO}:${SHA}"
docker tag "${ECR_REPO}:${SHA}" "${REGISTRY}/${ECR_REPO}:latest"

echo "→ pushing"
docker push "${REGISTRY}/${ECR_REPO}:${SHA}"
docker push "${REGISTRY}/${ECR_REPO}:latest"

echo "→ forcing a new deployment of ${ECS_SERVICE}"
aws ecs update-service \
  --cluster "$ECS_CLUSTER" \
  --service "$ECS_SERVICE" \
  --force-new-deployment \
  --region "$AWS_REGION" >/dev/null

echo "→ waiting for the service to stabilise"
aws ecs wait services-stable \
  --cluster "$ECS_CLUSTER" \
  --services "$ECS_SERVICE" \
  --region "$AWS_REGION"

echo "✓ deployed ${SHA}"
