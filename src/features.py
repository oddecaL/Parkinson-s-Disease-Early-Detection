from __future__ import annotations
import numpy as np
import pandas as pd
import librosa
from pathlib import Path

from config import CACHE_DIR, SAMPLE_RATE
from preprocessing import load_and_preprocess

FEATURE_NAMES = [
    "mfcc", "gfcc", "mel", "stft", "chroma", "tonnetz",
    "spectral_centroid", "spectral_contrast", "spectral_bandwidth",
    "zero_crossing_rate", "rms_energy",
]


def extract_features_from_segment(segment: np.ndarray, sr: int) -> np.ndarray:
    mfcc = librosa.feature.mfcc(y=segment, sr=sr, n_mfcc=13)
    mfcc_mean = mfcc.mean(axis=1)

    try:
        from spafe.features.gfcc import gfcc
        gfcc_feat = gfcc(segment, sr=sr, nfilts=13)
        if isinstance(gfcc_feat, tuple):
            gfcc_feat = gfcc_feat[0]
        gfcc_mean = np.mean(np.asarray(gfcc_feat), axis=1)
    except Exception:
        gfcc_mean = np.tile(np.mean(np.abs(segment)), 13)

    mel = librosa.feature.melspectrogram(y=segment, sr=sr)
    mel_mean = mel.mean(axis=1)
    stft = librosa.stft(segment)
    stft_mean = np.abs(stft).mean(axis=1)
    chroma = librosa.feature.chroma_stft(y=segment, sr=sr)
    chroma_mean = chroma.mean(axis=1)
    tonnetz = librosa.feature.tonnetz(y=segment, sr=sr)
    tonnetz_mean = tonnetz.mean(axis=1)

    features = [
        mfcc_mean,
        gfcc_mean[:13],
        mel_mean[:13],
        stft_mean[:128],
        chroma_mean[:12],
        tonnetz_mean[:6],
        np.array([librosa.feature.spectral_centroid(y=segment, sr=sr).mean()]),
        np.array(librosa.feature.spectral_contrast(y=segment, sr=sr).mean(axis=1)[:7]),
        np.array([librosa.feature.spectral_bandwidth(y=segment, sr=sr).mean()]),
        np.array([librosa.feature.zero_crossing_rate(segment).mean()]),
        np.array([np.sqrt(np.mean(segment**2))]),
    ]
    return np.concatenate([f for f in features if f is not None]).astype(np.float32)


def build_feature_cache(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, row in df.iterrows():
        cache_path = CACHE_DIR / f"{Path(row['path']).stem}_{row['subject_id']}.npz"
        if cache_path.exists():
            data = np.load(cache_path, allow_pickle=True)
            vecs = data["vectors"]
        else:
            segments = load_and_preprocess(row["path"])
            vecs = []
            for seg in segments:
                vecs.append(extract_features_from_segment(seg, SAMPLE_RATE))
            vecs = np.vstack(vecs) if vecs else np.zeros((1, 196), dtype=np.float32)
            np.savez(cache_path, vectors=vecs)
        rows.append({
            "path": row["path"],
            "subject_id": row["subject_id"],
            "label": row["label"],
            "dataset": row["dataset_key"],
            "vectors": vecs,
        })
    return pd.DataFrame(rows)
