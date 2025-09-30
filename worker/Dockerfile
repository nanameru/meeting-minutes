# GPU対応のPyTorchベースイメージ
FROM nvidia/cuda:12.1.0-runtime-ubuntu22.04

# 環境変数
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

# システムパッケージのインストール
RUN apt-get update && apt-get install -y \
    python3.10 \
    python3-pip \
    ffmpeg \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

# 作業ディレクトリ
WORKDIR /app

# 依存関係のインストール
COPY requirements.txt .
RUN pip3 install --no-cache-dir -r requirements.txt

# Workerスクリプトをコピー
COPY worker.py .

# 実行権限を付与
RUN chmod +x worker.py

# エントリーポイント
ENTRYPOINT ["python3", "worker.py"]