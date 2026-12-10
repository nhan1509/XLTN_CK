"""MFCC template matching for isolated words."""

import librosa
from numba import njit, prange
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


TEMPLATE_FRAMES = 24
WARP_RADIUS = 5


def pitch_contour(signal, frame_indices, sr, hop, fft):
    """Return a voiced mask and log pitch relative to this recording's median."""
    frame_size = 640
    margin = (frame_size - fft) // 2
    padded = np.pad(signal, margin)
    frames = librosa.util.frame(padded, frame_length=frame_size, hop_length=hop)
    pitch = librosa.yin(padded, fmin=70, fmax=440, sr=sr, frame_length=frame_size,
                        hop_length=hop, center=False)[frame_indices]
    frames = frames[:, frame_indices]
    correlation = librosa.autocorrelate(frames, max_size=sr // 70 + 2, axis=0)
    lag = np.rint(sr / pitch).astype(int)
    strength = correlation[lag, np.arange(len(pitch))] / np.maximum(correlation[0], 1e-10)
    voiced = strength >= 0.45
    relative = np.zeros_like(pitch)
    if np.count_nonzero(voiced) >= 3:
        logarithm = np.log2(pitch[voiced])
        relative[voiced] = np.clip(logarithm - np.median(logarithm), -1, 1)
    return np.column_stack((relative, voiced))


def trajectories(samples):
    acoustic_features = []
    pitch_features = []
    for sample in samples:
        mfcc = sample.features[:, :26].copy()
        # Reduce broad spectral differences between microphones and speakers.
        mfcc[:, 1:5] -= 0.65 * np.median(mfcc[:, 1:5], axis=0)
        mfcc[:, 0] *= 0.5
        mfcc[:, 13:] *= 0.55
        time = np.linspace(0, len(mfcc) - 1, TEMPLATE_FRAMES)
        frames = np.arange(len(mfcc))
        acoustic_features.append(np.stack([np.interp(time, frames, col) for col in mfcc.T], axis=1))
        contour = np.zeros((TEMPLATE_FRAMES, 2)) if sample.pitch is None else sample.pitch[np.rint(time).astype(int)]
        pitch_features.append(contour)
    return np.asarray(acoustic_features, dtype=np.float32), np.asarray(pitch_features, dtype=np.float32)


def fit_trajectory_svm(acoustics, word_ids):
    classifier = make_pipeline(StandardScaler(), SVC(C=5, gamma="scale"))
    return classifier.fit(trajectory_vectors(acoustics), word_ids)


def trajectory_vectors(acoustics):
    # Keep order at six points in the word while averaging short-time fluctuations.
    windows = acoustics.reshape(len(acoustics), 6, TEMPLATE_FRAMES // 6, -1)
    return windows.mean(axis=2).reshape(len(acoustics), -1)


@njit(cache=True)
def template_distance(query, template, query_pitch, template_pitch):
    size, dimensions = query.shape
    previous = np.full((2, size + 1), np.inf)
    previous[:, 0] = 0.0
    current = np.empty_like(previous)
    for i in range(1, size + 1):
        current.fill(np.inf)
        for j in range(max(1, i - WARP_RADIUS), min(size, i + WARP_RADIUS) + 1):
            distance = 0.0
            for dimension in range(dimensions):
                delta = query[i - 1, dimension] - template[j - 1, dimension]
                distance += delta * delta
            distance /= dimensions
            tone = 0.0
            if query_pitch[i - 1, 1] and template_pitch[j - 1, 1]:
                delta = query_pitch[i - 1, 0] - template_pitch[j - 1, 0]
                tone = 1.5 * delta * delta
            for view in range(2):
                cost = distance + view * tone
                current[view, j] = min(previous[view, j - 1] + 2 * cost,
                                       previous[view, j] + cost, current[view, j - 1] + cost)
        previous, current = current, previous
    return previous[:, size] / (2 * size)


@njit(cache=True, parallel=True)
def all_distances(queries, templates, query_pitch, template_pitch):
    distances = np.empty((len(queries), len(templates), 2), dtype=np.float32)
    for i in prange(len(queries)):
        for j in range(len(templates)):
            distances[i, j] = template_distance(queries[i], templates[j], query_pitch[i], template_pitch[j])
    return distances


def template_scores(acoustics, pitch, templates, word_ids):
    references, reference_pitch, reference_ids = templates
    distances = all_distances(acoustics, references, pitch, reference_pitch)
    per_word = []
    for word in word_ids:
        candidates = distances[:, reference_ids == word]
        neighbors = min(3, candidates.shape[1])
        closest = np.partition(candidates, neighbors - 1, axis=1)[:, :neighbors]
        per_word.append(-closest.mean(axis=1))
    return np.stack(per_word, axis=1)
