#!/usr/bin/env python3
"""
ローカルテスト用スクリプト
WebRTC VADの動作確認
"""

import numpy as np
import soundfile as sf
from worker import VADProcessor

def generate_test_audio(duration_sec=10, sample_rate=16000):
    """テスト用の音声データを生成（無音+ノイズ）"""
    total_samples = duration_sec * sample_rate
    audio = np.zeros(total_samples)
    
    # 音声区間を追加（ノイズで代用）
    # 1-3秒: 音声
    start1 = int(1.0 * sample_rate)
    end1 = int(3.0 * sample_rate)
    audio[start1:end1] = np.random.randn(end1 - start1) * 0.1
    
    # 5-8秒: 音声
    start2 = int(5.0 * sample_rate)
    end2 = int(8.0 * sample_rate)
    audio[start2:end2] = np.random.randn(end2 - start2) * 0.15
    
    return audio, sample_rate


def main():
    print("🧪 WebRTC VAD Test\n")
    
    # テスト音声を生成
    print("1️⃣ Generating test audio...")
    audio, sample_rate = generate_test_audio(duration_sec=10)
    
    # 一時ファイルに保存
    test_file = "/tmp/test_audio.wav"
    sf.write(test_file, audio, sample_rate)
    print(f"   ✅ Saved to {test_file}")
    
    # VAD処理
    print("\n2️⃣ Running VAD...")
    vad = VADProcessor(aggressiveness=2)
    segments = vad.detect_voice_segments(audio, sample_rate)
    
    # 結果表示
    print(f"\n3️⃣ Results:")
    print(f"   Total duration: {len(audio) / sample_rate:.2f}s")
    print(f"   Detected segments: {len(segments)}")
    
    for i, (start, end) in enumerate(segments, 1):
        print(f"   Segment {i}: {start:.2f}s - {end:.2f}s (duration: {end-start:.2f}s)")
    
    total_voice = sum(end - start for start, end in segments)
    print(f"\n   Total voice duration: {total_voice:.2f}s")
    print(f"   Voice ratio: {100 * total_voice / (len(audio) / sample_rate):.1f}%")
    
    # 期待値との比較
    print("\n4️⃣ Expected segments:")
    print("   Segment 1: ~1.0s - ~3.0s")
    print("   Segment 2: ~5.0s - ~8.0s")
    
    print("\n✅ Test complete!")


if __name__ == "__main__":
    main()