from pathlib import Path

import librosa
import numpy as np


SAMPLE_RATE = 16_000
FRAME_LENGTH = 400  # 25 ms
HOP_LENGTH = 160  # 10 ms
N_MFCC = 13
N_FFT = 512
TRIM_DB = 30


def middle_third(path: Path) -> np.ndarray:
    """Trim low-energy edges and return the middle third of the vowel."""
    if path.suffix.lower() != '.wav':
        raise ValueError(f'Cần một tệp WAV: {path}')
    audio, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)
    if audio.size < FRAME_LENGTH or not np.isfinite(audio).all():
        raise ValueError(f'Âm thanh quá ngắn hoặc không hợp lệ: {path}')

    # Centered RMS frames include the beginning and end of the recording.
    rms = librosa.feature.rms(y=audio, frame_length=FRAME_LENGTH, hop_length=HOP_LENGTH)[0]
    peak = rms.max()
    if peak <= np.finfo(audio.dtype).eps:
        raise ValueError(f'Tệp WAV chỉ chứa khoảng lặng: {path}')
    voiced = np.flatnonzero(rms >= peak * 10 ** (-TRIM_DB / 20))
    start = max(0, voiced[0] * HOP_LENGTH - FRAME_LENGTH // 2)
    end = min(audio.size, voiced[-1] * HOP_LENGTH + FRAME_LENGTH // 2)
    length = end - start
    middle = audio[start + length // 3 : start + 2 * length // 3]
    if middle.size < FRAME_LENGTH:
        raise ValueError(f'Vùng giữa nguyên âm ngắn hơn một khung 25 ms: {path}')
    return middle


def mfcc_frames(path: Path) -> np.ndarray:
    """Return the ordered T × 13 matrix before any time averaging."""
    audio = middle_third(path)
    # Keep librosa's centered frames and avoid an FFT-size warning for short audio.
    if audio.size < N_FFT:
        audio = librosa.util.fix_length(audio, size=N_FFT)
    coefficients = librosa.feature.mfcc(
        y=audio,
        sr=SAMPLE_RATE,
        n_mfcc=N_MFCC,
        n_fft=N_FFT,
        win_length=FRAME_LENGTH,
        hop_length=HOP_LENGTH,
    )
    return np.ascontiguousarray(coefficients.T)


def with_deltas(mfcc: np.ndarray) -> np.ndarray:
    """Return T × 39, with prefixes of width 13 and 26 for the smaller models."""
    delta1 = librosa.feature.delta(mfcc, axis=0, order=1, mode='nearest')
    delta2 = librosa.feature.delta(mfcc, axis=0, order=2, mode='nearest')
    return np.concatenate((mfcc, delta1, delta2), axis=1)
