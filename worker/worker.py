#!/usr/bin/env python3
"""
音声処理Worker
1. WebRTC VAD（CPU）で音声区間を検出
2. pyannote（GPU）で話者分離
"""

import argparse
import json
import os
import sys
import wave
from typing import List, Tuple

import numpy as np
import soundfile as sf
import webrtcvad
from google.cloud import storage
from pyannote.audio import Pipeline


class VADProcessor:
    """WebRTC VADを使用した音声区間検出（CPU処理）"""
    
    def __init__(self, aggressiveness: int = 2):
        """
        Args:
            aggressiveness: 0-3の積極度（0=最も寛容、3=最も厳格）
        """
        self.vad = webrtcvad.Vad(aggressiveness)
        self.sample_rate = 16000  # VADは16kHzを推奨
        self.frame_duration_ms = 30  # 10, 20, 30 msのいずれか
        self.frame_size = int(self.sample_rate * self.frame_duration_ms / 1000)
    
    def detect_voice_segments(
        self, 
        audio_data: np.ndarray, 
        sample_rate: int
    ) -> List[Tuple[float, float]]:
        """
        音声区間を検出
        
        Args:
            audio_data: 音声データ（モノラル）
            sample_rate: サンプリングレート
            
        Returns:
            音声区間のリスト [(開始時刻, 終了時刻), ...]（秒単位）
        """
        # 16kHzにリサンプリング（VAD要件）
        if sample_rate != self.sample_rate:
            audio_data = self._resample(audio_data, sample_rate, self.sample_rate)
        
        # int16に変換（VAD要件）
        audio_int16 = (audio_data * 32768).astype(np.int16)
        
        # フレーム単位でVAD実行
        voiced_frames = []
        for i in range(0, len(audio_int16) - self.frame_size, self.frame_size):
            frame = audio_int16[i:i + self.frame_size].tobytes()
            is_speech = self.vad.is_speech(frame, self.sample_rate)
            voiced_frames.append(is_speech)
        
        # 連続する音声フレームをセグメントにマージ
        segments = self._merge_segments(voiced_frames)
        
        return segments
    
    def _resample(
        self, 
        audio: np.ndarray, 
        orig_sr: int, 
        target_sr: int
    ) -> np.ndarray:
        """簡易リサンプリング（線形補間）"""
        from scipy import signal
        duration = len(audio) / orig_sr
        target_length = int(duration * target_sr)
        return signal.resample(audio, target_length)
    
    def _merge_segments(
        self, 
        voiced_frames: List[bool],
        min_segment_duration: float = 0.5,
        padding_duration: float = 0.3
    ) -> List[Tuple[float, float]]:
        """
        音声フレームをセグメントにマージ
        
        Args:
            voiced_frames: フレームごとの音声判定結果
            min_segment_duration: 最小セグメント長（秒）
            padding_duration: セグメント前後のパディング（秒）
        """
        frame_duration = self.frame_duration_ms / 1000.0
        min_frames = int(min_segment_duration / frame_duration)
        padding_frames = int(padding_duration / frame_duration)
        
        segments = []
        start_frame = None
        
        for i, is_voiced in enumerate(voiced_frames):
            if is_voiced and start_frame is None:
                # 音声開始
                start_frame = max(0, i - padding_frames)
            elif not is_voiced and start_frame is not None:
                # 音声終了
                end_frame = min(len(voiced_frames), i + padding_frames)
                
                # 最小長チェック
                if end_frame - start_frame >= min_frames:
                    start_time = start_frame * frame_duration
                    end_time = end_frame * frame_duration
                    segments.append((start_time, end_time))
                
                start_frame = None
        
        # 最後のセグメント処理
        if start_frame is not None:
            end_frame = len(voiced_frames)
            if end_frame - start_frame >= min_frames:
                start_time = start_frame * frame_duration
                end_time = end_frame * frame_duration
                segments.append((start_time, end_time))
        
        return segments


class DiarizationProcessor:
    """Pyannoteを使用した話者分離（GPU処理）"""
    
    def __init__(self, hf_token: str):
        """
        Args:
            hf_token: Hugging Face トークン
        """
        print("Loading pyannote pipeline...")
        self.pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1",
            use_auth_token=hf_token
        )
        
        # GPU利用可能なら使用
        import torch
        if torch.cuda.is_available():
            self.pipeline.to(torch.device("cuda"))
            print("Using GPU for diarization")
        else:
            print("Using CPU for diarization")
    
    def process(self, audio_path: str) -> dict:
        """
        話者分離を実行
        
        Args:
            audio_path: 音声ファイルパス
            
        Returns:
            話者分離結果
        """
        print(f"Running diarization on {audio_path}...")
        diarization = self.pipeline(audio_path)
        
        # 結果を整形
        results = []
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            results.append({
                "start": turn.start,
                "end": turn.end,
                "speaker": speaker,
                "duration": turn.end - turn.start
            })
        
        return {
            "segments": results,
            "num_speakers": len(set(r["speaker"] for r in results))
        }


class AudioWorker:
    """メインワーカー"""
    
    def __init__(self, hf_token: str):
        self.vad = VADProcessor(aggressiveness=2)
        self.diarization = DiarizationProcessor(hf_token)
        self.storage_client = storage.Client()
    
    def download_from_gcs(self, gs_uri: str, local_path: str):
        """GCSからファイルをダウンロード"""
        print(f"Downloading {gs_uri} to {local_path}...")
        
        # gs://bucket/path から bucket と path を抽出
        gs_uri = gs_uri.replace("gs://", "")
        bucket_name, blob_path = gs_uri.split("/", 1)
        
        bucket = self.storage_client.bucket(bucket_name)
        blob = bucket.blob(blob_path)
        blob.download_to_filename(local_path)
        
        print(f"Downloaded {local_path}")
    
    def upload_to_gcs(self, local_path: str, gs_uri: str):
        """ファイルをGCSにアップロード"""
        print(f"Uploading {local_path} to {gs_uri}...")
        
        gs_uri = gs_uri.replace("gs://", "")
        bucket_name, blob_path = gs_uri.split("/", 1)
        
        bucket = self.storage_client.bucket(bucket_name)
        blob = bucket.blob(blob_path)
        blob.upload_from_filename(local_path)
        
        print(f"Uploaded to {gs_uri}")
    
    def process(self, input_gs_uri: str, output_gs_uri: str):
        """
        音声処理のメインフロー
        
        1. GCSから音声ファイルをダウンロード
        2. WebRTC VADで音声区間を検出（CPU）
        3. Pyannoteで話者分離（GPU）
        4. 結果をGCSにアップロード
        """
        # ダウンロード
        input_path = "/tmp/input.wav"
        self.download_from_gcs(input_gs_uri, input_path)
        
        # 音声読み込み
        print("Loading audio...")
        audio_data, sample_rate = sf.read(input_path)
        
        # ステレオの場合はモノラルに変換
        if len(audio_data.shape) > 1:
            audio_data = audio_data.mean(axis=1)
        
        # VADで音声区間を検出
        print("Detecting voice segments with WebRTC VAD (CPU)...")
        voice_segments = self.vad.detect_voice_segments(audio_data, sample_rate)
        print(f"Found {len(voice_segments)} voice segments")
        
        total_voice_duration = sum(end - start for start, end in voice_segments)
        total_duration = len(audio_data) / sample_rate
        print(f"Total voice duration: {total_voice_duration:.2f}s / {total_duration:.2f}s "
              f"({100 * total_voice_duration / total_duration:.1f}%)")
        
        # 話者分離
        diarization_result = self.diarization.process(input_path)
        
        # 結果を統合
        result = {
            "input_uri": input_gs_uri,
            "output_uri": output_gs_uri,
            "vad": {
                "voice_segments": [
                    {"start": start, "end": end, "duration": end - start}
                    for start, end in voice_segments
                ],
                "total_voice_duration": total_voice_duration,
                "total_duration": total_duration,
                "voice_ratio": total_voice_duration / total_duration
            },
            "diarization": diarization_result
        }
        
        # 結果を保存
        output_path = "/tmp/output.json"
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        
        # GCSにアップロード
        self.upload_to_gcs(output_path, output_gs_uri)
        
        print("✅ Processing complete!")
        return result


def main():
    parser = argparse.ArgumentParser(description="Audio processing worker")
    parser.add_argument("--input", required=True, help="Input GCS URI (gs://...)")
    parser.add_argument("--output", required=True, help="Output GCS URI (gs://...)")
    args = parser.parse_args()
    
    # Hugging Face トークン取得
    hf_token = os.environ.get("MEETING_HF_TOKEN")
    if not hf_token:
        print("❌ Error: MEETING_HF_TOKEN environment variable not set")
        sys.exit(1)
    
    # 処理実行
    worker = AudioWorker(hf_token)
    worker.process(args.input, args.output)


if __name__ == "__main__":
    main()