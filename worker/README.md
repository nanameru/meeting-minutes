# Audio Processing Worker

WebRTC VAD + Pyannote を使用した音声処理ワーカー

## 🎯 機能

1. **WebRTC VAD（CPU）** - 音声区間検出
   - 無音区間を除外
   - リアルタイム処理可能
   - CPUのみで高速動作

2. **Pyannote（GPU）** - 話者分離
   - 高精度な話者識別
   - GPU加速

## 🏗️ アーキテクチャ

```
音声ファイル (GCS)
    ↓
WebRTC VAD (CPU)
    ↓ (音声区間のみ抽出)
Pyannote Diarization (GPU)
    ↓
結果 JSON (GCS)
```

## 📦 依存関係

- **py-webrtcvad**: 軽量VAD（CPUのみ）
- **pyannote.audio**: 話者分離（GPU推奨）
- **google-cloud-storage**: GCS連携

## 🚀 使い方

### 1. イメージのビルド

```bash
# Artifact Registryを作成（初回のみ）
gcloud artifacts repositories create audio-processing \
  --repository-format=docker \
  --location=asia-northeast1 \
  --project=encoded-victory-440718-k6

# Docker認証
gcloud auth configure-docker asia-northeast1-docker.pkg.dev

# ビルド＆プッシュ
chmod +x build.sh
./build.sh
```

### 2. ローカルテスト

```bash
# 環境変数を設定
export MEETING_HF_TOKEN="your_huggingface_token"
export GOOGLE_APPLICATION_CREDENTIALS="/path/to/service-account-key.json"

# Docker実行
docker run --rm \
  --gpus all \
  -e MEETING_HF_TOKEN \
  -e GOOGLE_APPLICATION_CREDENTIALS=/tmp/key.json \
  -v ${GOOGLE_APPLICATION_CREDENTIALS}:/tmp/key.json:ro \
  asia-northeast1-docker.pkg.dev/encoded-victory-440718-k6/audio-processing/worker:latest \
  --input gs://audio-processing-studio/uploads/test.wav \
  --output gs://audio-processing-studio/outputs/result.json
```

### 3. Vertex AI Custom Jobで実行

APIの `/jobs` エンドポイントを使用：

```bash
curl -X POST http://localhost:8000/jobs \
  -H "Content-Type: application/json" \
  -d '{
    "input_gs_uri": "gs://audio-processing-studio/uploads/test.wav",
    "output_gs_uri": "gs://audio-processing-studio/outputs/result.json"
  }'
```

## 📊 出力形式

```json
{
  "input_uri": "gs://...",
  "output_uri": "gs://...",
  "vad": {
    "voice_segments": [
      {"start": 0.5, "end": 5.2, "duration": 4.7},
      {"start": 6.1, "end": 10.3, "duration": 4.2}
    ],
    "total_voice_duration": 8.9,
    "total_duration": 15.0,
    "voice_ratio": 0.593
  },
  "diarization": {
    "segments": [
      {
        "start": 0.5,
        "end": 3.2,
        "speaker": "SPEAKER_00",
        "duration": 2.7
      },
      {
        "start": 3.5,
        "end": 5.2,
        "speaker": "SPEAKER_01",
        "duration": 1.7
      }
    ],
    "num_speakers": 2
  }
}
```

## 💰 コスト最適化

VADによる音声区間抽出で、GPU処理時間を大幅削減：

- 例：30分の音声で実際の発話は15分の場合
  - VAD処理: 数秒（CPU、コスト極小）
  - GPU処理: 15分の音声のみ（50%削減！）

## 🔧 パラメータ調整

`worker.py` の `VADProcessor` で調整可能：

```python
# VADの積極度（0-3）
aggressiveness=2  # デフォルト

# 最小セグメント長（秒）
min_segment_duration=0.5

# パディング（秒）
padding_duration=0.3
```

## 🐛 トラブルシューティング

### GPU が認識されない
```bash
# nvidia-docker2 が必要
docker run --gpus all nvidia/cuda:12.1.0-runtime-ubuntu22.04 nvidia-smi
```

### Hugging Face トークンエラー
```bash
# pyannoteモデルへのアクセス許可が必要
# https://huggingface.co/pyannote/speaker-diarization-3.1
```

### GCS権限エラー
```bash
# サービスアカウントに必要な権限：
# - storage.objects.get（読み取り）
# - storage.objects.create（書き込み）
```

## 📝 ライセンス

MIT