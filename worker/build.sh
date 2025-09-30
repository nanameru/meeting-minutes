#!/bin/bash
# WorkerイメージをビルドしてGoogle Artifact Registryにプッシュ

set -e

# 設定
PROJECT_ID="encoded-victory-440718-k6"
REGION="asia-northeast1"
REPOSITORY="audio-processing"
IMAGE_NAME="worker"
TAG="latest"

# フルイメージ名
IMAGE_URI="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPOSITORY}/${IMAGE_NAME}:${TAG}"

echo "🔨 Building Docker image..."
docker build -t ${IMAGE_URI} .

echo "📤 Pushing to Artifact Registry..."
docker push ${IMAGE_URI}

echo "✅ Image pushed successfully!"
echo "Image URI: ${IMAGE_URI}"
echo ""
echo "Update your API environment variable:"
echo "export WORKER_IMAGE_URI=\"${IMAGE_URI}\"" 