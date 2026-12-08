from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np


SAMPLE_RATE = 16_000
FRAME_LENGTH = 400  # 25 ms
HOP_LENGTH = 160  # 10 ms
N_MFCC = 13
N_FFT = 512
TRIM_DB = 30
FEATURE_PROFILE = 'bai2_continuous_rms'


@dataclass(frozen=True)
class Segmentation:
    audio: np.ndarray
    voiced: tuple[int, int]
    stable: tuple[int, int]


def segment_audio(path: Path) -> Segmentation:
    if path.suffix.lower() != '.wav':
        raise ValueError(f'Cần một tệp WAV: {path}')
    audio, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)
    if not audio.size or not np.isfinite(audio).all():
        raise ValueError(f'Âm thanh quá ngắn hoặc không hợp lệ: {path}')

    padded = np.pad(audio, FRAME_LENGTH // 2)
    frames = librosa.util.frame(padded, frame_length=FRAME_LENGTH, hop_length=HOP_LENGTH)
    rms = np.sqrt(np.mean(frames ** 2, axis=0))
    peak = float(rms.max())
    if peak <= 1e-7:
        raise ValueError(f'Tệp WAV chỉ chứa khoảng lặng: {path}')

    noise = float(np.quantile(rms, 0.1))
    threshold = min(peak * 0.25, max(peak * 10 ** (-TRIM_DB / 20), 3 * noise))
    active = np.flatnonzero(rms >= threshold)
    # Bridge at most two quiet frames, then keep the region with most energy.
    regions = np.split(active, np.flatnonzero(np.diff(active) > 3) + 1)
    region = max(regions, key=lambda candidate: float(np.sum(rms[candidate] ** 2)))

    start = max(0, int(region[0]) * HOP_LENGTH - FRAME_LENGTH // 2)
    end = min(audio.size, int(region[-1]) * HOP_LENGTH + FRAME_LENGTH // 2)
    third = (end - start) // 3
    return Segmentation(audio, (start, end), (start + third, end - third))


def mfcc_frames(path: Path) -> np.ndarray:
    segment = segment_audio(path)
    audio = segment.audio[slice(*segment.stable)]
    if audio.size < N_FFT:
        audio = np.pad(audio, (0, N_FFT - audio.size))
    coefficients = librosa.feature.mfcc(
        y=audio,
        sr=SAMPLE_RATE,
        n_mfcc=N_MFCC,
        n_fft=N_FFT,
        win_length=FRAME_LENGTH,
        hop_length=HOP_LENGTH,
        center=False,
        n_mels=40,
    )
    return np.ascontiguousarray(coefficients.T)


def extract_features(path: Path) -> np.ndarray:
    """Compute the 39 features once. The 13 and 26 models use the corresponding prefix."""
    mfcc = mfcc_frames(path)
    delta1 = librosa.feature.delta(mfcc, axis=0, order=1, mode='nearest')
    delta2 = librosa.feature.delta(mfcc, axis=0, order=2, mode='nearest')
    return np.concatenate((mfcc, delta1, delta2), axis=1)
