from __future__ import annotations
import numpy as np
import librosa
import soundfile as sf
from pathlib import Path

from config import AMP_MAX, SAMPLE_RATE, SEGMENT_SECONDS, OVERLAP


def normalize_audio(y: np.ndarray, target_max: float = AMP_MAX) -> np.ndarray:
    peak = np.max(np.abs(y))
    if peak == 0:
        return y
    return y * (target_max / peak)


def segment_audio(y: np.ndarray, sr: int, segment_len: float = SEGMENT_SECONDS, overlap: float = OVERLAP) -> list[np.ndarray]:
    hop = int(sr * segment_len * (1 - overlap))
    win = int(sr * segment_len)
    if len(y) < win:
        y = np.pad(y, (0, win - len(y)))
    segments = []
    start = 0
    while start + win <= len(y):
        segments.append(y[start:start + win])
        start += hop
    if not segments:
        segments.append(y[:win])
    return segments


def load_and_preprocess(path: str | Path, sr: int = SAMPLE_RATE) -> list[np.ndarray]:
    y, file_sr = sf.read(path, always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    y = y.astype(np.float32)
    if len(y) > 0 and file_sr != sr:
        y = librosa.resample(y, orig_sr=file_sr, target_sr=sr)
    y = normalize_audio(y)
    return segment_audio(y, sr=sr)
