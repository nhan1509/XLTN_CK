"""BT1 - Nhan dang 5 nguyen am /a,e,i,o,u/ bang FFT va Euclidean.

MOT FILE PYTHON DUY NHAT (khong import bat ky file .py nao khac trong du an).
Phu thuoc: numpy, scipy, matplotlib. Python >= 3.10.

Chay tu thu muc goc du an:
    python bt1/bt1.py --dataset Dataset_vowels --output bt1/results

Chi ve lai tat ca do thi tu cac ket qua da luu:
    python bt1/bt1.py --dataset Dataset_vowels --output bt1/results --plots-only

B1-B8: RMS -> 1/3 giua -> Hamming + FFT -> vector trung binh -> 5 mau
       -> Euclidean -> du doan tung file -> accuracy va confusion matrix.
B9-B12: 4 cach bieu dien raw/L2/log/log+L2 x 3 NFFT = 12 cau hinh;
        chon cau hinh theo LOSO tren tap TRAIN roi moi danh gia TEST.

Quan trong: Muc dich goc cua BT1 giu NGUYEN toan bo NFFT chieu de tinh
Euclidean. Anh minh hoa chi HIEN THI 0..8000 Hz, khong cat vector.
KHONG dung ket qua tap test de chon phuong phap cai tien.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
import scipy
from scipy.io import wavfile


LABELS = tuple("aeiou")
SAMPLE_RATE = 16_000
FRAME_LENGTH = 400  # 25 ms at 16 kHz
HOP_LENGTH = 160  # 10 ms at 16 kHz
TRIM_DB = 30.0
FFT_LENGTHS = (512, 1024, 2048)
SPLIT_DIRS = {
    "train": "NguyenAmHuanLuyen-16k",
    "test": "NguyenAmKiemThu-16k",
}
COLORS = ("#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7")
HERE = Path(__file__).resolve().parent


@dataclass
class Recording:
    split: str
    speaker: str
    label: str
    relative_path: str
    sha256: str
    audio: np.ndarray
    rms_starts: np.ndarray
    rms: np.ndarray
    threshold: float
    speech_start: int
    speech_end: int  # End-exclusive sample index.
    middle_start: int
    middle_end: int  # End-exclusive sample index.
    n_frames: int
    vectors: dict[int, np.ndarray]


def frame_signal(audio: np.ndarray) -> np.ndarray:
    """Return complete frames only: T x 400, hop 160; no centering/padding."""
    if len(audio) < FRAME_LENGTH:
        raise ValueError("Audio segment is shorter than one 25 ms frame.")
    return np.lib.stride_tricks.sliding_window_view(audio, FRAME_LENGTH)[::HOP_LENGTH]


def mean_fft_vector(frames: np.ndarray, n_fft: int) -> np.ndarray:
    """Compute mean(|FFT(window * frame)|), retaining all N FFT bins."""
    if frames.ndim != 2 or frames.shape[1] != FRAME_LENGTH or not len(frames):
        raise ValueError("Expected a non-empty T x 400 frame matrix.")
    if n_fft < FRAME_LENGTH:
        raise ValueError("n_fft must be at least the physical frame length.")
    windowed = frames * np.hamming(FRAME_LENGTH)
    # Magnitude is taken BEFORE averaging; averaging complex FFTs is different.
    magnitudes = np.abs(np.fft.fft(windowed, n=n_fft, axis=1))
    vector = magnitudes.mean(axis=0)
    if vector.shape != (n_fft,) or not np.isfinite(vector).all():
        raise ValueError("Invalid FFT feature vector.")
    return vector


def load_recording(path: Path, dataset: Path, split: str) -> Recording:
    """PCM16 -> floating samples -> DC removal -> RMS bounds -> middle third."""
    sample_rate, raw = wavfile.read(path)
    if sample_rate != SAMPLE_RATE or raw.ndim != 1 or raw.dtype != np.int16:
        raise ValueError(f"Expected mono 16 kHz PCM16 WAV: {path}")
    if len(raw) < FRAME_LENGTH:
        raise ValueError(f"WAV is shorter than 25 ms: {path}")

    # This conversion only changes PCM units; it is not per-file peak/RMS
    # normalization. All files retain their relative recording amplitudes.
    audio = raw.astype(np.float64) / 32768.0
    audio -= audio.mean()
    all_frames = frame_signal(audio)
    rms = np.sqrt(np.mean(all_frames**2, axis=1))
    peak = float(rms.max())
    if not np.isfinite(peak) or peak <= np.finfo(float).eps:
        raise ValueError(f"Silent or invalid WAV: {path}")
    threshold = peak * 10.0 ** (-TRIM_DB / 20.0)
    active = np.flatnonzero(rms >= threshold)
    speech_start = int(active[0] * HOP_LENGTH)
    speech_end = int(active[-1] * HOP_LENGTH + FRAME_LENGTH)
    speech_length = speech_end - speech_start
    middle_start = speech_start + speech_length // 3
    middle_end = speech_start + 2 * speech_length // 3
    middle = audio[middle_start:middle_end]
    if len(middle) < FRAME_LENGTH:
        raise ValueError(f"Middle third is shorter than 25 ms: {path}")
    frames = frame_signal(middle)
    return Recording(
        split=split,
        speaker=path.parent.name,
        label=path.stem.lower(),
        relative_path=path.relative_to(dataset).as_posix(),
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        audio=audio,
        rms_starts=np.arange(len(rms)) * HOP_LENGTH,
        rms=rms,
        threshold=threshold,
        speech_start=speech_start,
        speech_end=speech_end,
        middle_start=middle_start,
        middle_end=middle_end,
        n_frames=len(frames),
        vectors={n: mean_fft_vector(frames, n) for n in FFT_LENGTHS},
    )


def discover_files(dataset: Path) -> dict[str, list[Path]]:
    """Validate the supplied speaker-based split without changing it."""
    result: dict[str, list[Path]] = {}
    speakers_by_split: dict[str, set[str]] = {}
    for split, directory in SPLIT_DIRS.items():
        root = dataset / directory
        if not root.is_dir():
            raise ValueError(f"Missing dataset directory: {root}")
        speakers = sorted(p for p in root.iterdir() if p.is_dir())
        if not speakers:
            raise ValueError(f"No speaker directories found: {root}")
        speakers_by_split[split] = {p.name for p in speakers}
        files = []
        for speaker in speakers:
            wavs = sorted(p for p in speaker.iterdir() if p.is_file() and p.suffix.lower() == ".wav")
            if sorted(p.stem.lower() for p in wavs) != list(LABELS):
                raise ValueError(f"Need exactly a/e/i/o/u.wav for speaker: {speaker}")
            files.extend(wavs)
        result[split] = files
    overlap = speakers_by_split["train"] & speakers_by_split["test"]
    if overlap:
        raise ValueError(f"Speakers occur in both train and test: {sorted(overlap)}")
    return result


def make_templates(train_vectors: np.ndarray, train_labels: np.ndarray) -> np.ndarray:
    """One file per speaker/vowel; therefore every speaker gets equal weight."""
    return np.stack([train_vectors[train_labels == label].mean(axis=0) for label in LABELS])


def predict_vectors(test_vectors: np.ndarray, templates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    distances = np.linalg.norm(test_vectors[:, None, :] - templates[None, :, :], axis=2)
    predicted = np.asarray(LABELS)[np.argmin(distances, axis=1)]
    return predicted, distances


def confusion_counts(true: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    lookup = {label: index for index, label in enumerate(LABELS)}
    matrix = np.zeros((len(LABELS), len(LABELS)), dtype=int)
    for actual, guess in zip(true, predicted, strict=True):
        matrix[lookup[str(actual)], lookup[str(guess)]] += 1
    return matrix


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def manifest_row(recording: Recording) -> dict:
    return {
        "split": recording.split,
        "speaker": recording.speaker,
        "label": recording.label,
        "relative_path": recording.relative_path,
        "sample_rate_hz": SAMPLE_RATE,
        "sample_count": len(recording.audio),
        "duration_seconds": len(recording.audio) / SAMPLE_RATE,
        "speech_start_sample": recording.speech_start,
        "speech_end_sample_exclusive": recording.speech_end,
        "middle_start_sample": recording.middle_start,
        "middle_end_sample_exclusive": recording.middle_end,
        "speech_start_seconds": recording.speech_start / SAMPLE_RATE,
        "speech_end_seconds": recording.speech_end / SAMPLE_RATE,
        "middle_start_seconds": recording.middle_start / SAMPLE_RATE,
        "middle_end_seconds": recording.middle_end / SAMPLE_RATE,
        "middle_complete_frames": recording.n_frames,
        "rms_threshold": recording.threshold,
        "sha256": recording.sha256,
    }


def finish_figure(fig, path: Path) -> None:
    fig.savefig(path, dpi=180, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def plot_segmentation(recording: Recording, output: Path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 6.4), sharex=True, layout="constrained")
    time = np.arange(len(recording.audio)) / SAMPLE_RATE
    speech = np.array([recording.speech_start, recording.speech_end]) / SAMPLE_RATE
    middle = np.array([recording.middle_start, recording.middle_end]) / SAMPLE_RATE
    for ax in axes:
        ax.axvspan(*speech, color="#9ecae1", alpha=0.30, label="Detected vowel interval")
        ax.axvspan(*middle, color="#2ca25f", alpha=0.27, label="Middle third used for FFT")
        ax.axvline(middle[0], color="#238b45", ls="--", lw=1)
        ax.axvline(middle[1], color="#238b45", ls="--", lw=1)
        ax.grid(alpha=0.18)
        ax.set_xlim(0, time[-1])
    axes[0].plot(time, recording.audio, color="#244a73", lw=0.65)
    axes[0].set_ylabel("Amplitude (PCM / 32768, DC removed)")
    axes[0].legend(loc="upper right", fontsize=9)
    centers = (recording.rms_starts + FRAME_LENGTH / 2) / SAMPLE_RATE
    axes[1].plot(centers, recording.rms, color="#244a73", lw=1.3, label="25 ms RMS")
    axes[1].axhline(recording.threshold, color="#d95f02", ls="--", label="Peak RMS - 30 dB")
    axes[1].set(xlabel="Time in the original WAV (seconds)", ylabel="RMS amplitude")
    axes[1].legend(loc="upper right", fontsize=9)
    fig.suptitle(f"BT1 preprocessing | {recording.speaker}/{recording.label}.wav\n"
                 f"Middle third: {middle[0]:.3f}-{middle[1]:.3f} s | {recording.n_frames} complete FFT frames", fontsize=13)
    finish_figure(fig, output / "segmentation_example.png")


def plot_prototypes(templates: np.ndarray, n_fft: int, output: Path) -> None:
    """Display the 5 FFT prototypes over 0-8 kHz only (plot change only).

    Keep the original full NFFT-length feature vectors for Euclidean matching.
    Because the input WAV is real, FFT bins 0..NFFT//2 represent the
    non-negative frequencies; the remaining bins mirror those frequencies.
    """
    frequency = np.fft.rfftfreq(n_fft, d=1 / SAMPLE_RATE)
    positive_bins = n_fft // 2 + 1
    fig, ax = plt.subplots(figsize=(10, 5.4), layout="constrained")
    for label, color, template in zip(LABELS, COLORS, templates, strict=True):
        ax.plot(frequency, template[:positive_bins], color=color, label=f"/{label}/", lw=1.3)
    ax.set(xlabel="Tần số (Hz)", ylabel="Biên độ phổ FFT trung bình",
           title=f"Năm vector đặc trưng nguyên âm | N_FFT = {n_fft} (phổ dương)",
           xlim=(0, SAMPLE_RATE / 2))
    ax.grid(alpha=0.20)
    ax.legend(ncol=5)
    finish_figure(fig, output / f"prototypes_nfft_{n_fft}.png")


def plot_scatter(train: np.ndarray, labels: np.ndarray, templates: np.ndarray, output: Path) -> None:
    # Fixed before seeing test accuracy. Python indexes 32/96 at NFFT=1024
    # correspond exactly to 500/1500 Hz; these are original FFT coordinates.
    n_fft, first, second = 1024, 32, 96
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 6.3), layout="constrained")
    for ax in axes:
        for index, (label, color) in enumerate(zip(LABELS, COLORS, strict=True)):
            selected = train[labels == label]
            ax.scatter(selected[:, first], selected[:, second], s=36, alpha=0.70,
                       color=color, label=f"/{label}/ ({len(selected)} files)", edgecolor="white", linewidth=0.35)
            ax.scatter(templates[index, first], templates[index, second], marker="*", s=240,
                       color=color, edgecolor="#202020", linewidth=1.0, zorder=5)
        ax.set(xlabel=f"FFT [{first}] = {first * SAMPLE_RATE / n_fft:.0f} Hz (linear magnitude)",
               ylabel=f"FFT [{second}] = {second * SAMPLE_RATE / n_fft:.0f} Hz (linear magnitude)")
        ax.grid(alpha=0.20)
    handles, legend_labels = axes[0].get_legend_handles_labels()
    handles.append(Line2D([], [], marker="*", linestyle="None", markersize=13,
                          markerfacecolor="#dddddd", markeredgecolor="#202020"))
    legend_labels.append("Class template (mean across speakers)")
    axes[0].legend(handles, legend_labels, fontsize=8, loc="upper right")
    axes[0].set_title(f"All {len(train)} training recordings (full range)")
    axes[1].set(title="Detail of the dense region (same coordinates)", xlim=(-0.1, 5.5), ylim=(-0.025, 1.6))
    # A display-only zoom exposes overlapping points; the full panel retains
    # every training sample, including outliers. No classifier input changes.
    axes[0].add_patch(Rectangle((0, 0), 5.5, 1.6, fill=False, ls="--", lw=1.2, edgecolor="#666666"))
    fig.suptitle("Training vowels in two original FFT coordinates | NFFT = 1024\n"
                 "Each dot is one recording; recognition still uses all 1024 coordinates", fontsize=13)
    finish_figure(fig, output / "scatter_2d_nfft_1024.png")


def plot_accuracy(rows: list[dict], counts: dict, output: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.8, 5.4), layout="constrained")
    values = [row["accuracy_percent"] for row in rows]
    bars = ax.bar([str(row["n_fft"]) for row in rows], values, color=["#6baed6", "#4292c6", "#2171b5"], width=0.56)
    for bar, row in zip(bars, rows, strict=True):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5,
                f"{row['accuracy_percent']:.2f}%\n{row['correct']}/{row['total']}", ha="center", va="bottom")
    ax.set(ylim=(0, 105), xlabel="NFFT (number of feature coordinates)", ylabel="Test accuracy (%)",
           title="BT1: mean FFT templates + Euclidean distance\n"
                 f"Supplied split: {counts['train']['speakers']} train speakers / {counts['test']['speakers']} test speakers")
    ax.set_yticks(range(0, 101, 20))
    ax.yaxis.grid(alpha=0.20)
    ax.set_axisbelow(True)
    finish_figure(fig, output / "accuracy_comparison.png")


def plot_confusion(matrix: np.ndarray, n_fft: int, output: Path) -> None:
    total = int(matrix.sum())
    correct = int(np.trace(matrix))
    best_diagonal = int(matrix.diagonal().max())
    errors = matrix.copy()
    np.fill_diagonal(errors, 0)
    worst_error = int(errors.max())
    errors_by_vowel = matrix.sum(axis=1) - matrix.diagonal()
    most_misrecognized = np.flatnonzero(errors_by_vowel == errors_by_vowel.max())
    fig, ax = plt.subplots(figsize=(7.6, 6.6), layout="constrained")
    image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=max(int(matrix.max()), 1))
    for row, col in np.ndindex(matrix.shape):
        value = int(matrix[row, col])
        ax.text(col, row, str(value), ha="center", va="center", fontsize=13,
                color="white" if value > image.norm.vmax * 0.55 else "#202020")
        if row == col and value == best_diagonal:
            ax.add_patch(Rectangle((col - .45, row - .45), .9, .9, fill=False, lw=2.7, edgecolor="#1b9e77"))
        elif row != col and worst_error > 0 and value == worst_error:
            ax.add_patch(Rectangle((col - .45, row - .45), .9, .9, fill=False, lw=2.7, edgecolor="#e6550d"))
    vowel_names = [f"/{v}/" for v in LABELS]
    ax.set(xticks=range(len(LABELS)), yticks=range(len(LABELS)), xticklabels=vowel_names,
           yticklabels=vowel_names, xlabel="Nhãn dự đoán", ylabel="Nhãn đúng")
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    fig.suptitle(f"Ma trận nhầm lẫn | N_FFT = {n_fft} | {correct}/{total} = {100 * correct / total:.2f}%")
    if errors_by_vowel.max() > 0:
        for index in most_misrecognized:
            tick = ax.get_yticklabels()[int(index)]
            tick.set_color("#7b3294")
            tick.set_weight("bold")
    fig.colorbar(image, ax=ax, label="Số file kiểm thử", shrink=0.77)
    fig.supxlabel("Viền xanh đánh dấu nguyên âm đúng nhiều nhất.\n"
                  "Nhãn tím đánh dấu nguyên âm sai nhiều nhất theo tổng từng hàng.\n"
                  "Viền cam đánh dấu cặp nhầm lẫn xảy ra nhiều nhất.",
                  fontsize=9)
    finish_figure(fig, output / "confusion_matrix_best.png")


def run_baseline(dataset: Path, output: Path) -> dict:
    files = discover_files(dataset)
    counts = {
        split: {"speakers": len({p.parent.name for p in paths}), "files": len(paths)}
        for split, paths in files.items()
    }
    print(
        f"Dataset split: {counts['train']['speakers']} train speakers / "
        f"{counts['train']['files']} train WAVs; "
        f"{counts['test']['speakers']} test speakers / "
        f"{counts['test']['files']} test WAVs.",
        flush=True,
    )
    print("Reading WAVs and computing frozen FFT features...", flush=True)
    recordings = {
        split: [load_recording(path, dataset, split) for path in paths]
        for split, paths in files.items()
    }
    train_hashes = {item.sha256 for item in recordings["train"]}
    duplicates = [item.relative_path for item in recordings["test"] if item.sha256 in train_hashes]
    if duplicates:
        raise ValueError(f"Identical WAV bytes occur across train and test: {duplicates}")

    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "manifest.csv", [manifest_row(item) for split in SPLIT_DIRS for item in recordings[split]])
    train_labels = np.asarray([item.label for item in recordings["train"]])
    test_labels = np.asarray([item.label for item in recordings["test"]])
    accuracy_rows = []
    matrices = {}
    for n_fft in FFT_LENGTHS:
        train = np.stack([item.vectors[n_fft] for item in recordings["train"]])
        test = np.stack([item.vectors[n_fft] for item in recordings["test"]])
        templates = make_templates(train, train_labels)
        predicted, distances = predict_vectors(test, templates)
        matrix = confusion_counts(test_labels, predicted)
        matrices[n_fft] = matrix
        correct = int(np.sum(test_labels == predicted))
        total = len(test_labels)
        if matrix.sum() != total or np.trace(matrix) != correct:
            raise RuntimeError("Prediction/confusion-matrix consistency check failed.")
        accuracy_rows.append({"n_fft": n_fft, "feature_dimensions": n_fft,
                              "frequency_spacing_hz": SAMPLE_RATE / n_fft,
                              "train_speakers": counts["train"]["speakers"],
                              "test_speakers": counts["test"]["speakers"],
                              "correct": correct, "total": total, "accuracy_percent": 100 * correct / total})
        rows = []
        for item, guess, row in zip(recordings["test"], predicted, distances, strict=True):
            is_correct = item.label == guess
            rows.append({"file": item.relative_path, "speaker": item.speaker,
                         "true_label": item.label, "predicted_label": str(guess),
                         "correct": int(is_correct), "status": "Đúng" if is_correct else "Sai",
                         **{f"distance_{label}": float(value) for label, value in zip(LABELS, row, strict=True)}})
        write_csv(output / f"predictions_nfft_{n_fft}.csv", rows)
        write_csv(output / f"confusion_matrix_nfft_{n_fft}.csv", [
            {"true_label": label, **{f"predicted_{v}": int(value) for v, value in zip(LABELS, row, strict=True)},
             "total": int(row.sum())}
            for label, row in zip(LABELS, matrix, strict=True)
        ])
        np.savez_compressed(
            output / f"features_nfft_{n_fft}.npz",
            X_train=train, X_test=test, prototypes=templates, labels=np.asarray(LABELS),
            y_train=train_labels, y_test=test_labels,
            speakers_train=np.asarray([item.speaker for item in recordings["train"]]),
            speakers_test=np.asarray([item.speaker for item in recordings["test"]]),
            train_paths=np.asarray([item.relative_path for item in recordings["train"]]),
            test_paths=np.asarray([item.relative_path for item in recordings["test"]]),
            predicted_labels=predicted, distances=distances,
        )
        plot_prototypes(templates, n_fft, output)
        if n_fft == 1024:
            plot_scatter(train, train_labels, templates, output)
        print(f"NFFT={n_fft}: {correct}/{total} correct ({100 * correct / total:.2f}%).", flush=True)

    write_csv(output / "accuracy.csv", accuracy_rows)
    best = min(accuracy_rows, key=lambda row: (-row["correct"], row["n_fft"]))
    best_n_fft = best["n_fft"]
    best_matrix = matrices[best_n_fft]
    write_csv(output / "confusion_matrix_best.csv", [
        {"true_label": label, **{f"predicted_{v}": int(value) for v, value in zip(LABELS, row, strict=True)},
         "total": int(row.sum())}
        for label, row in zip(LABELS, best_matrix, strict=True)
    ])
    diagonal = best_matrix.diagonal()
    off_diagonal = best_matrix.copy()
    np.fill_diagonal(off_diagonal, 0)
    most_confused = np.argwhere((off_diagonal == off_diagonal.max()) & (off_diagonal > 0))
    sample = next((r for r in recordings["train"] if r.speaker == "01MDA" and r.label == "a"), recordings["train"][0])
    plot_segmentation(sample, output)
    plot_accuracy(accuracy_rows, counts, output)
    plot_confusion(best_matrix, best_n_fft, output)
    summary = {
        "task": "BT1: mean FFT magnitude templates + Euclidean distance",
        "counts": counts,
        "labels": list(LABELS),
        "split": {
            "directories": SPLIT_DIRS,
            "speakers": {split: sorted({item.speaker for item in recs}) for split, recs in recordings.items()},
            "source": "supplied_dataset_directories",
            "note": "Speaker and file counts are derived from the supplied dataset directories.",
            "speaker_overlap": [],
            "identical_wav_bytes_across_splits": [],
        },
        "preprocessing": {
            "sample_rate_hz": SAMPLE_RATE,
            "channels": "mono",
            "pcm_to_float": "int16 / 32768.0",
            "dc_removal": "subtract full-recording mean",
            "rms_frame_samples": FRAME_LENGTH,
            "rms_hop_samples": HOP_LENGTH,
            "rms_threshold": "peak RMS * 10**(-30/20)",
            "vowel_bounds": "first active frame start through last active frame end; endpoints end-exclusive",
            "stable_region": "middle third of detected vowel interval",
            "frame_samples": FRAME_LENGTH,
            "hop_samples": HOP_LENGTH,
            "frame_ms": 25,
            "hop_ms": 10,
            "frame_padding": "none; final incomplete physical frame is discarded",
            "window": "numpy.hamming(400), symmetric",
            "fft_lengths": list(FFT_LENGTHS),
            "fft_padding": "zero-padding each 400-sample window to NFFT",
            "feature": "mean(abs(fft(windowed_frames, n=NFFT)), axis=frames), all NFFT bins",
            "class_template": "arithmetic mean of per-file feature vectors; each speaker one vote per vowel",
            "distance": "Euclidean over all NFFT coordinates",
            "peak_or_rms_amplitude_normalization": False,
            "log_transform": False,
            "l2_feature_normalization": False,
            "preemphasis": False,
            "parameter_selection_on_test": False,
        },
        "accuracy": accuracy_rows,
        "highest_observed_test_accuracy_nfft": best_n_fft,
        "best_observed_note": "Descriptive comparison required by BT1; not hyperparameter selection validated on unseen data. Ties choose smaller NFFT for the displayed matrix.",
        "best_observed_correct_by_vowel": {label: int(value) for label, value in zip(LABELS, diagonal, strict=True)},
        "best_observed_errors_by_vowel": {
            label: int(value) for label, value in zip(LABELS, best_matrix.sum(axis=1) - diagonal, strict=True)
        },
        "best_observed_most_correct_vowels": [LABELS[i] for i in np.flatnonzero(diagonal == diagonal.max())],
        "best_observed_most_misrecognized_vowels": [
            LABELS[i] for i in np.flatnonzero(
                (best_matrix.sum(axis=1) - diagonal) == (best_matrix.sum(axis=1) - diagonal).max()
            )
        ] if np.any(best_matrix.sum(axis=1) - diagonal) else [],
        "best_observed_most_confused_ordered_pairs": [
            {"true_label": LABELS[int(row)], "predicted_label": LABELS[int(col)], "count": int(best_matrix[row, col])}
            for row, col in most_confused
        ],
        "scatter": {"split": "train", "n_fft": 1024, "zero_based_coordinates": [32, 96],
                    "frequencies_hz": [500, 1500], "one_point": "one speaker-vowel file",
                    "dimension_selection": "fixed before test evaluation",
                    "display": "full range plus a display-only zoom of the same original coordinates"},
        "segmentation_example": sample.relative_path,
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "scipy": scipy.__version__, "matplotlib": matplotlib.__version__},
    }
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Results written to: {output}", flush=True)
    return summary




# === B9-B12: CAC PHEP BIEN DOI DAC TRUNG VA CHON BANG TRAIN-CV ===
NP_LABELS = np.asarray(LABELS)
NFFTS = FFT_LENGTHS
MODES = (
    ("raw", "FFT goc"),
    ("l2", "FFT + L2"),
    ("log", "log(1 + FFT)"),
    ("log_l2", "log(1 + FFT) + L2"),
)

def read_npz(folder: Path, nfft: int) -> dict[str, np.ndarray]:
    file = folder / f"features_nfft_{nfft}.npz"
    if not file.is_file():
        raise FileNotFoundError(
            f"Khong tim thay {file}. Hay chay bt1.py de tao features truoc."
        )
    with np.load(file, allow_pickle=False) as z:
        required = ("X_train", "y_train", "speakers_train", "X_test", "y_test")
        missing = [key for key in required if key not in z]
        if missing:
            raise KeyError(f"File {file} thieu cac key: {missing}")
        data = {name: z[name].copy() for name in required}
        for optional_key in ("test_paths", "train_paths", "speakers_test"):
            if optional_key in z:
                data[optional_key] = z[optional_key].copy()

    for field in ("X_train", "X_test"):
        if data[field].ndim != 2 or data[field].shape[1] != nfft:
            raise ValueError(f"{file}: shape {field} khong dung NFFT={nfft}")
        if not np.isfinite(data[field]).all() or (data[field] < 0).any():
            raise ValueError(f"{file}: {field} co du lieu FFT khong hop le")

    if len(data["y_train"]) != len(data["X_train"]):
        raise ValueError(f"{file}: y_train khong khop X_train")
    if len(data["speakers_train"]) != len(data["X_train"]):
        raise ValueError(f"{file}: speakers_train khong khop X_train")
    if len(data["y_test"]) != len(data["X_test"]):
        raise ValueError(f"{file}: y_test khong khop X_test")

    data["y_train"] = data["y_train"].astype(str)
    data["y_test"] = data["y_test"].astype(str)
    data["speakers_train"] = data["speakers_train"].astype(str)
    if "speakers_test" in data:
        train_speakers = set(data["speakers_train"])
        test_speakers = set(data["speakers_test"].astype(str))
        if train_speakers.intersection(test_speakers):
            raise ValueError(f"{file}: phat hien nguoi noi trung train/test")
    valid_labels = set(NP_LABELS)
    if not set(data["y_train"]).issubset(valid_labels) or not set(data["y_test"]).issubset(valid_labels):
        raise ValueError(f"{file}: nhan nguyen am ngoai a/e/i/o/u")
    return data


def l2_rows(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, 1e-12)


def transform(x: np.ndarray, mode: str) -> np.ndarray:
    """Moi file -> mot vector. Khong hoc tham so tu train hoac test."""
    x = np.asarray(x, dtype=np.float64)
    if mode not in {item[0] for item in MODES}:
        raise ValueError(f"Mode khong hop le: {mode}")
    if "log" in mode:
        x = np.log1p(x)
    if "l2" in mode:
        x = l2_rows(x)
    return x


def make_mode_templates(x_train: np.ndarray, y_train: np.ndarray, mode: str) -> np.ndarray:
    """Trung binh vector theo nguyen am, tu TRAIN duy nhat."""
    templates = []
    for label in NP_LABELS:
        group = x_train[y_train == label]
        if len(group) == 0:
            raise ValueError(f"Tap train thieu nhan /{label}/")
        templates.append(group.mean(axis=0))
    templates = np.stack(templates)
    if "l2" in mode:
        # Chuan hoa ca vector mau: so khop Euclidean giua cac vector don vi.
        templates = l2_rows(templates)
    return templates


def predict_euclidean(x: np.ndarray, templates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    distances = np.linalg.norm(x[:, None, :] - templates[None, :, :], axis=2)
    return NP_LABELS[np.argmin(distances, axis=1)], distances


def train_cv(data: dict[str, np.ndarray], mode: str) -> tuple[int, int]:
    """LOSO: 1 nguoi train lam validation, nguoi con lai tao 5 mau."""
    x = transform(data["X_train"], mode)
    y = data["y_train"]
    speaker = data["speakers_train"]
    predicted = np.empty(len(y), dtype="<U1")

    for held_out in np.unique(speaker):
        valid = speaker == held_out
        train = ~valid
        templates = make_mode_templates(x[train], y[train], mode)
        predicted[valid], _ = predict_euclidean(x[valid], templates)

    return int(np.sum(predicted == y)), len(y)


def train_all_predict_test(data: dict[str, np.ndarray], mode: str):
    x_train = transform(data["X_train"], mode)
    x_test = transform(data["X_test"], mode)
    templates = make_mode_templates(x_train, data["y_train"], mode)
    return predict_euclidean(x_test, templates)


def write_csv_rows(path: Path, rows: list[dict], headers: list[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)


def confusion_improved(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    m = np.zeros((5, 5), dtype=int)
    for actual, pred in zip(y_true, y_pred):
        m[np.where(NP_LABELS == actual)[0][0], np.where(NP_LABELS == pred)[0][0]] += 1
    return m


def plot_cv(rows: list[dict], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ticks = np.arange(len(NFFTS))
    width = 0.19
    for i, (mode, display_name) in enumerate(MODES):
        acc = [next(r["accuracy_percent"] for r in rows
                    if r["nfft"] == n and r["mode"] == mode)
               for n in NFFTS]
        bars = ax.bar(ticks + (i - 1.5) * width, acc, width, label=display_name)
        for b, value in zip(bars, acc):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.6,
                    f"{value:.1f}", ha="center", fontsize=8)
    ax.set_xticks(ticks, [str(n) for n in NFFTS])
    ax.set(ylim=(0, 106), xlabel="NFFT", ylabel="Accuracy (%)",
           title="BT1 - Leave-one-speaker-out tren 140 file TRAIN")
    ax.legend(ncol=2, fontsize=9)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out / "train_cv_comparison.png", dpi=180)
    plt.close(fig)


def plot_test_comparison(raw_correct: int, selected_correct: int,
                         total: int, selected: dict, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5.3))
    labels = ["FFT goc + Euclidean", f"{selected['mode']} + Euclidean"]
    values = [100 * raw_correct / total, 100 * selected_correct / total]
    bars = ax.bar(labels, values, color=["#668bb5", "#329978"], width=0.5)
    for bar, correct, value in zip(bars, [raw_correct, selected_correct], values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 2,
                f"{correct}/{total} = {value:.2f}%", ha="center", fontsize=11)
    ax.set(ylim=(0, 106), ylabel="Accuracy (%)",
           title=f"BT1 - Test 70 file, NFFT = {selected['nfft']}")
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out / "test_baseline_vs_selected.png", dpi=180)
    plt.close(fig)


def plot_selected_prototypes(templates: np.ndarray, mode: str, nfft: int, out: Path) -> None:
    """Only PLOT positive frequencies; classifier retains all NFFT coordinates."""
    frequencies = np.fft.rfftfreq(nfft, d=1.0 / 16000.0)
    bins = nfft // 2 + 1
    fig, ax = plt.subplots(figsize=(10.2, 5.6), layout="constrained")
    colors = ("#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7")
    for label, color, vector in zip(NP_LABELS, colors, templates, strict=True):
        ax.plot(frequencies, vector[:bins], lw=1.5, color=color, label=f"/{label}/")
    ax.set(xlim=(0, 8000), xlabel="Tan so (Hz)",
           ylabel="Gia tri dac trung sau log(1+FFT) va L2" if mode == "log_l2" else "Bien do dac trung",
           title=f"Nam vector mau sau cai tien | {mode}, NFFT={nfft}")
    ax.legend(ncol=5)
    ax.grid(alpha=0.22)
    fig.savefig(out / "prototypes_selected_positive.png", dpi=180, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def plot_per_vowel(rows: list[dict], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.6, 5.4), layout="constrained")
    x = np.arange(len(rows))
    width = 0.32
    b0 = ax.bar(x - width/2, [r["baseline_correct"] for r in rows], width,
                label="FFT goc", color="#668bb5")
    b1 = ax.bar(x + width/2, [r["selected_correct"] for r in rows], width,
                label="FFT log + L2", color="#329978")
    for bars in (b0, b1):
        for b in bars:
            ax.text(b.get_x() + b.get_width()/2, b.get_height()+0.15,
                    str(int(b.get_height())), ha="center", fontsize=10)
    ax.set(xlabel="Nguyen am", ylabel="So file dung / 14",
           title="So sanh so file nhan dang dung theo tung nguyen am", ylim=(0, 16))
    ax.set_xticks(x, [f"/{r['vowel']}/" for r in rows])
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    fig.savefig(out / "per_vowel_comparison.png", dpi=180, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def plot_confusion_selected(matrix: np.ndarray, mode: str, nfft: int, out: Path) -> None:
    """Highlight top-correct vowel, top-error vowel(s), and worst confused pairs."""
    correct_by_class = np.diag(matrix)
    errors_by_class = matrix.sum(axis=1) - correct_by_class
    errors = matrix.copy()
    np.fill_diagonal(errors, 0)
    max_pair = int(errors.max())
    fig, ax = plt.subplots(figsize=(8.2, 7), layout="constrained")
    im = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=max(int(matrix.max()), 1))
    for (i, j), value in np.ndenumerate(matrix):
        ax.text(j, i, str(int(value)), ha="center", va="center", fontsize=13,
                color="white" if value > im.norm.vmax * 0.55 else "#202020")
        if i == j and value == correct_by_class.max():
            ax.add_patch(Rectangle((j-.45, i-.45), .9, .9, fill=False,
                                   lw=3, edgecolor="#189861"))
        elif i != j and max_pair > 0 and value == max_pair:
            ax.add_patch(Rectangle((j-.45, i-.45), .9, .9, fill=False,
                                   lw=3, edgecolor="#e36b1b"))
    names = [f"/{x}/" for x in NP_LABELS]
    ax.set(xticks=np.arange(5), yticks=np.arange(5), xticklabels=names,
           yticklabels=names, xlabel="Nhan du doan", ylabel="Nhan dung")
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    if errors_by_class.max() > 0:
        for idx in np.flatnonzero(errors_by_class == errors_by_class.max()):
            ax.get_yticklabels()[int(idx)].set_color("#85349b")
            ax.get_yticklabels()[int(idx)].set_weight("bold")
    fig.suptitle(f"Confusion matrix - {mode}, NFFT={nfft} | "
                 f"{int(np.trace(matrix))}/{int(matrix.sum())} dung", fontsize=13)
    fig.colorbar(im, ax=ax, label="So file")
    fig.supxlabel("Vien xanh: dung nhieu nhat  |  Nhan tim: sai nhieu nhat\n"
                  "Vien cam: cap nham lan xay ra nhieu nhat", fontsize=10)
    fig.savefig(out / "confusion_test_selected.png", dpi=180, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def run_experiment(features_dir: Path, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)

    # Chi doc dac trung FFT; khong can tai tinh FFT hay sua bt1.py.
    all_data = {n: read_npz(features_dir, n) for n in NFFTS}
    reference = all_data[NFFTS[0]]
    for n in NFFTS[1:]:
        current = all_data[n]
        for key in ("y_train", "y_test", "speakers_train", "train_paths", "test_paths"):
            if key in reference and key in current and not np.array_equal(reference[key], current[key]):
                raise ValueError(f"NFFT {n}: thu tu tap du lieu khong khop NFFT {NFFTS[0]} ({key})")
    rows = []
    for n in NFFTS:
        data = all_data[n]
        for mode, _ in MODES:
            correct, total = train_cv(data, mode)
            rows.append({
                "nfft": n, "mode": mode, "cv_correct": correct,
                "cv_total": total, "accuracy_percent": round(100 * correct / total, 6)
            })
            print(f"Train CV | NFFT={n}, {mode:<7}: {correct}/{total} = {100*correct/total:.2f}%")

    write_csv_rows(output / "train_cv_comparison.csv", rows,
              ["nfft", "mode", "cv_correct", "cv_total", "accuracy_percent"])
    plot_cv(rows, output)

    # Chon cau hinh CHI TU TRAIN CV, truoc khi xem y_test.
    mode_priority = {mode: i for i, (mode, _) in enumerate(MODES)}
    selected = min(rows,
                   key=lambda row: (-row["cv_correct"], row["nfft"], mode_priority[row["mode"]]))
    print(f"\nCHON THEO TRAIN CV: NFFT={selected['nfft']}, mode={selected['mode']}")

    data = all_data[selected["nfft"]]
    y_test = data["y_test"]
    raw_predictions, raw_distances = train_all_predict_test(data, "raw")
    selected_predictions, distances = train_all_predict_test(data, selected["mode"])
    raw_correct = int(np.sum(raw_predictions == y_test))
    selected_correct = int(np.sum(selected_predictions == y_test))
    total = len(y_test)

    print(f"TEST BASELINE : {raw_correct}/{total} = {100 * raw_correct / total:.2f}%")
    print(f"TEST SELECTED : {selected_correct}/{total} = {100 * selected_correct / total:.2f}%")

    paths = data.get("test_paths", np.asarray([f"test_{i+1}" for i in range(total)]))
    pred_rows = []
    comparison_predictions = []
    for path, actual, pred, dist, base_pred, base_dist in zip(
            paths, y_test, selected_predictions, distances, raw_predictions, raw_distances, strict=True):
        row = {"file": str(path), "true_label": str(actual),
               "predicted_label": str(pred), "correct": int(actual == pred),
               "status": "Đúng" if actual == pred else "Sai"}
        row.update({f"distance_{lab}": float(v) for lab, v in zip(NP_LABELS, dist)})
        pred_rows.append(row)
        comparison_predictions.append({
            "file": str(path), "true_label": str(actual),
            "baseline_predicted": str(base_pred),
            "baseline_status": "Đúng" if actual == base_pred else "Sai",
            "selected_predicted": str(pred),
            "selected_status": "Đúng" if actual == pred else "Sai",
            "corrected_by_selected": int(actual != base_pred and actual == pred),
            "regressed_by_selected": int(actual == base_pred and actual != pred),
        })
    write_csv_rows(output / "test_predictions_comparison.csv", comparison_predictions,
              ["file", "true_label", "baseline_predicted", "baseline_status",
               "selected_predicted", "selected_status", "corrected_by_selected", "regressed_by_selected"])
    write_csv_rows(output / "test_predictions_selected.csv", pred_rows,
              ["file", "true_label", "predicted_label", "correct", "status"] +
              [f"distance_{lab}" for lab in NP_LABELS])

    comparison_rows = [
        {"method": "raw", "nfft": selected["nfft"], "correct": raw_correct,
         "total": total, "accuracy_percent": round(100 * raw_correct / total, 6)},
        {"method": selected["mode"], "nfft": selected["nfft"], "correct": selected_correct,
         "total": total, "accuracy_percent": round(100 * selected_correct / total, 6)},
    ]
    write_csv_rows(output / "test_comparison.csv", comparison_rows,
              ["method", "nfft", "correct", "total", "accuracy_percent"])

    matrix = confusion_improved(y_test, selected_predictions)
    write_csv_rows(output / "confusion_test_selected.csv", [
        {"true_label": str(label),
         **{f"predicted_{lab}": int(matrix[i, j]) for j, lab in enumerate(NP_LABELS)}}
        for i, label in enumerate(NP_LABELS)
    ], ["true_label"] + [f"predicted_{lab}" for lab in NP_LABELS])

    per_vowel_rows = []
    for label in NP_LABELS:
        valid = y_test == label
        count = int(valid.sum())
        per_vowel_rows.append({
            "vowel": str(label), "total": count,
            "baseline_correct": int(np.sum(raw_predictions[valid] == y_test[valid])),
            "selected_correct": int(np.sum(selected_predictions[valid] == y_test[valid])),
        })
    write_csv_rows(output / "per_vowel_comparison.csv", per_vowel_rows,
              ["vowel", "total", "baseline_correct", "selected_correct"])

    x_train = transform(data["X_train"], selected["mode"])
    templates = make_mode_templates(x_train, data["y_train"], selected["mode"])
    np.savez_compressed(output / "selected_templates.npz", prototypes=templates,
                        labels=NP_LABELS, nfft=np.array(selected["nfft"]),
                        mode=np.array(selected["mode"]))
    plot_selected_prototypes(templates, selected["mode"], selected["nfft"], output)
    plot_per_vowel(per_vowel_rows, output)
    plot_test_comparison(raw_correct, selected_correct, total, selected, output)
    plot_confusion_selected(matrix, selected["mode"], selected["nfft"], output)

    summary = {
        "classifier": "Euclidean with class-mean FFT templates",
        "feature_variants": [name for name, _ in MODES],
        "selection": "leave-one-speaker-out validation using train speakers only",
        "selected_mode": selected["mode"],
        "selected_nfft": selected["nfft"],
        "selected_train_cv_correct": selected["cv_correct"],
        "selected_train_cv_total": selected["cv_total"],
        "baseline_test_correct": raw_correct,
        "selected_test_correct": selected_correct,
        "test_newly_correct": sum(row["corrected_by_selected"] for row in comparison_predictions),
        "test_newly_wrong": sum(row["regressed_by_selected"] for row in comparison_predictions),
        "feature_transform": "G=log1p(mean(abs(FFT))) then L2-normalize G; normalize class template after mean",
        "plot_display": "0..8000Hz positive frequencies only; Euclidean retains all NFFT bins",
        "test_total": total,
        "note": "Selected config is chosen by TRAIN CV, not by test accuracy. "
                "If test labels were previously used during development, report the test "
                "results as exploratory rather than a fully untouched independent estimate."
    }
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("\nDa luu cac file CSV, JSON va PNG tai:", output.resolve())



# === BIEU DO BO SUNG: HAMMING, FFT TRUNG BINH, KHOANG CACH ===

def plot_hamming_and_mean_fft(recording: Recording, output: Path, nfft: int = 1024) -> None:
    """Use exactly the middle-third frames computed by the main pipeline."""
    middle = recording.audio[recording.middle_start:recording.middle_end]
    frames = frame_signal(middle)
    frame = frames[len(frames) // 2]
    window = np.hamming(FRAME_LENGTH)
    time_ms = 1000.0 * np.arange(FRAME_LENGTH) / SAMPLE_RATE

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.7, 7), sharex=True,
                                   layout="constrained")
    ax1.plot(time_ms, window, lw=2.2, color="#1864ab", label="Hamming")
    ax1.fill_between(time_ms, 0, window, alpha=.1, color="#1864ab")
    ax1.set(title="(a) Cua so Hamming - 400 mau = 25 ms", ylabel="He so cua so", ylim=(0, 1.08))
    ax1.legend()
    ax1.grid(alpha=.2)
    ax2.plot(time_ms, frame, lw=1.05, color="#83919b", label="Khung goc")
    ax2.plot(time_ms, frame * window, lw=1.3, color="#c55a25", label="Sau Hamming")
    ax2.set(title="(b) Mot khung nguyen am truoc va sau Hamming",
            ylabel="Bien do", xlabel="Thoi gian trong khung (ms)")
    ax2.legend()
    ax2.grid(alpha=.2)
    fig.suptitle(f"BT1 - Minh hoa Hamming | {recording.speaker}/{recording.label}.wav", fontsize=14)
    finish_figure(fig, output / "bt1_hamming_window.png")

    windowed = frames * window[None, :]
    magnitudes = np.abs(np.fft.fft(windowed, n=nfft, axis=1))
    averaged = magnitudes.mean(axis=0)
    frequencies = np.fft.rfftfreq(nfft, d=1 / SAMPLE_RATE)
    positive = nfft // 2 + 1
    spectra = magnitudes[:, :positive]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.5, 7.4), sharex=True,
                                   layout="constrained")
    for i, row in enumerate(spectra):
        ax1.plot(frequencies, row, lw=.8, alpha=.55)
        ax2.plot(frequencies, row, lw=.7, alpha=.16, color="#83919b")
    ax1.set(title=f"(a) Pho bien do FFT cua {len(frames)} khung 25 ms",
            ylabel="Bien do |FFT|")
    ax2.plot(frequencies, averaged[:positive], lw=2.6, color="#d9480f",
             label="FFT trung binh cua file")
    ax2.set(title="(b) Lay trung binh M pho -> 1 vector NFFT chieu",
            xlabel="Tan so (Hz) - hien thi 0..8000 Hz", ylabel="Bien do |FFT|", xlim=(0, 8000))
    ax2.legend()
    for ax in (ax1, ax2):
        ax.grid(alpha=.2)
    fig.suptitle(f"BT1 - FFT trung binh | {recording.speaker}/{recording.label}.wav | NFFT={nfft}")
    finish_figure(fig, output / "bt1_mean_fft_per_file.png")

    fig, axes = plt.subplots(3, 1, figsize=(10.6, 8.3), layout="constrained")
    axes[0].plot(np.arange(FRAME_LENGTH) / SAMPLE_RATE * 1000, frame, color="#3584b6", lw=1)
    axes[0].set(title="(a) Khung tin hieu 25 ms", ylabel="Bien do")
    axes[1].plot(np.arange(FRAME_LENGTH) / SAMPLE_RATE * 1000, frame*window, color="#c55a25", lw=1)
    axes[1].set(title="(b) Khung sau cua so Hamming", ylabel="Bien do")
    axes[2].plot(frequencies, np.abs(np.fft.fft(frame*window, n=nfft))[:positive],
                 color="#25967b", lw=1.4)
    axes[2].set(title=f"(c) |FFT| cua mot khung - NFFT={nfft}",
                xlabel="Tan so (Hz)", ylabel="Bien do", xlim=(0, 8000))
    for ax in axes:
        ax.grid(alpha=.20)
    fig.suptitle("BT1 - Chia khung, cua so Hamming va FFT")
    finish_figure(fig, output / "bt1_framing_hamming_fft.png")


def plot_baseline_extras(features: dict[str, np.ndarray], matrix: np.ndarray,
                         output: Path, nfft: int) -> None:
    """Further supporting charts; inputs are the original FFT vectors."""
    y = features["y_train"].astype(str)
    x = features["X_train"]
    templates = features["prototypes"]
    d = np.linalg.norm(x[:, None, :] - templates[None, :, :], axis=2)

    fig, ax = plt.subplots(figsize=(8.7, 5.4), layout="constrained")
    groups = [d[y == label, i] for i, label in enumerate(LABELS)]
    ax.boxplot(groups, labels=[f"/{x}/" for x in LABELS], showmeans=True)
    ax.set(title=f"Khoang cach file train den vector mau cung nguyen am | NFFT={nfft}",
           xlabel="Nguyen am", ylabel="Khoang cach Euclidean")
    ax.grid(axis="y", alpha=.2)
    finish_figure(fig, output / "bt1_train_distance_boxplot.png")

    template_d = np.linalg.norm(templates[:, None, :] - templates[None, :, :], axis=2)
    fig, ax = plt.subplots(figsize=(7.3, 6.1), layout="constrained")
    im = ax.imshow(template_d, cmap="YlGnBu")
    for i, j in np.ndindex(template_d.shape):
        ax.text(j, i, f"{template_d[i, j]:.2f}", ha="center", va="center", fontsize=10)
    ax.set(xticks=range(5), yticks=range(5),
           xticklabels=[f"/{v}/" for v in LABELS], yticklabels=[f"/{v}/" for v in LABELS],
           title=f"Khoang cach giua nam vector mau | NFFT={nfft}")
    fig.colorbar(im, ax=ax, label="Khoang cach Euclidean")
    finish_figure(fig, output / "bt1_prototype_distance_heatmap.png")

    correct = matrix.diagonal()
    wrong = matrix.sum(axis=1) - correct
    xs = np.arange(5)
    fig, ax = plt.subplots(figsize=(8.2, 5.2), layout="constrained")
    ax.bar(xs, correct, label="Dung", color="#289875")
    ax.bar(xs, wrong, bottom=correct, label="Sai", color="#d9776b")
    for i, (c, w) in enumerate(zip(correct, wrong)):
        ax.text(i, c/2, str(c), ha="center", va="center", fontsize=12, color="white")
        if w:
            ax.text(i, c+w/2, str(w), ha="center", va="center", fontsize=12)
    ax.set(xticks=xs, xticklabels=[f"/{v}/" for v in LABELS],
           ylabel="So file test", xlabel="Nguyen am", ylim=(0, matrix.sum(axis=1).max()+2),
           title=f"So file nhan dang dung/sai theo nguyen am | NFFT={nfft}")
    ax.legend()
    ax.grid(axis="y", alpha=.2)
    finish_figure(fig, output / "bt1_accuracy_per_vowel.png")

    test_d = features["distances"]
    test_labels = features["y_test"].astype(str)
    # Chon toi da 3 file cua moi nguyen am de anh khong bi qua dong.
    chosen = np.concatenate([np.flatnonzero(test_labels == label)[:3] for label in LABELS])
    fig, ax = plt.subplots(figsize=(9.5, 6.6), layout="constrained")
    image = ax.imshow(test_d[chosen], aspect="auto", cmap="YlGnBu_r")
    ax.set(xticks=range(5), xticklabels=[f"/{v}/" for v in LABELS],
           yticks=np.arange(len(chosen)),
           yticklabels=[f"{i+1}. /{test_labels[k]}/" for i, k in enumerate(chosen)],
           xlabel="Vector mau du doan", ylabel="File test (nhan dung)",
           title=f"Nam khoang cach Euclidean cua 15 file test mau | NFFT={nfft}")
    for i, idx in enumerate(chosen):
        ax.add_patch(Rectangle((int(np.argmin(test_d[idx]))-.48, i-.46), .96, .92,
                               fill=False, edgecolor="#ef6c00", lw=1.8))
    fig.colorbar(image, ax=ax, label="Khoang cach")
    finish_figure(fig, output / "bt1_test_distances.png")


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Khong tim thay file ket qua: {path}")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def save_predictions_all_nffts(output: Path) -> None:
    """One 70-row table for the three required NFFT settings."""
    predictions = {n: read_csv_rows(output / f"predictions_nfft_{n}.csv") for n in FFT_LENGTHS}
    first = predictions[FFT_LENGTHS[0]]
    combined = []
    for i, row in enumerate(first):
        r = {"file": row["file"], "true_label": row["true_label"]}
        for n in FFT_LENGTHS:
            current = predictions[n][i]
            if current["file"] != row["file"] or current["true_label"] != row["true_label"]:
                raise ValueError("Sai thu tu file test giua cac NFFT")
            r[f"predicted_{n}"] = current["predicted_label"]
            r[f"status_{n}"] = current["status"]
        combined.append(r)
    write_csv(output / "predictions_all_nffts.csv", combined)


def replot_from_saved_results(dataset: Path, output: Path) -> None:
    """Rebuild charts from CSV/NPZ without redoing CV or test predictions."""
    if not (output / "summary.json").is_file():
        raise FileNotFoundError("Chua co summary.json; hay chay BT1 lan dau khong co --plots-only")
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    for nfft in FFT_LENGTHS:
        with np.load(output / f"features_nfft_{nfft}.npz", allow_pickle=False) as z:
            feat = {key: z[key].copy() for key in z.files}
        plot_prototypes(feat["prototypes"], nfft, output)
        if nfft == 1024:
            plot_scatter(feat["X_train"], feat["y_train"], feat["prototypes"], output)
    accuracy_rows = []
    for r in read_csv_rows(output / "accuracy.csv"):
        accuracy_rows.append({"n_fft": int(r["n_fft"]), "correct": int(r["correct"]),
                              "total": int(r["total"]), "accuracy_percent": float(r["accuracy_percent"])})
    plot_accuracy(accuracy_rows, summary["counts"], output)
    best_nfft = int(summary["highest_observed_test_accuracy_nfft"])
    with np.load(output / f"features_nfft_{best_nfft}.npz", allow_pickle=False) as z:
        best_feat = {key: z[key].copy() for key in z.files}
    matrix = confusion_counts(best_feat["y_test"], best_feat["predicted_labels"])
    plot_confusion(matrix, best_nfft, output)
    plot_baseline_extras(best_feat, matrix, output, best_nfft)
    train_folder = dataset / SPLIT_DIRS["train"]
    if train_folder.is_dir():
        wavs = sorted(train_folder.glob("*/*.wav"))
        if wavs:
            sample = next((p for p in wavs if p.parent.name == "01MDA" and p.stem == "a"), wavs[0])
            recording = load_recording(sample, dataset, "train")
            plot_segmentation(recording, output)
            plot_hamming_and_mean_fft(recording, output)
    improved_dir = output / "fft_euclidean_experiments"
    if (improved_dir / "summary.json").is_file():
        selected_info = json.loads((improved_dir / "summary.json").read_text(encoding="utf-8"))
        cv_rows = [{"nfft": int(r["nfft"]), "mode": r["mode"],
                    "accuracy_percent": float(r["accuracy_percent"])}
                   for r in read_csv_rows(improved_dir / "train_cv_comparison.csv")]
        plot_cv(cv_rows, improved_dir)
        with np.load(improved_dir / "selected_templates.npz", allow_pickle=False) as z:
            improved_templates, nfft, mode = z["prototypes"], int(z["nfft"]), str(z["mode"])
        plot_selected_prototypes(improved_templates, mode, nfft, improved_dir)
        selected_rows = read_csv_rows(improved_dir / "per_vowel_comparison.csv")
        plot_per_vowel(selected_rows, improved_dir)
        plot_test_comparison(int(selected_info["baseline_test_correct"]),
                             int(selected_info["selected_test_correct"]),
                             int(selected_info["test_total"]),
                             {"nfft": nfft, "mode": mode}, improved_dir)
        matrix_rows = read_csv_rows(improved_dir / "confusion_test_selected.csv")
        lookup = {row["true_label"]: row for row in matrix_rows}
        improved_matrix = np.array([[int(lookup[label][f"predicted_{other}"])
                                     for other in LABELS] for label in LABELS])
        plot_confusion_selected(improved_matrix, mode, nfft, improved_dir)
    print("Da ve lai cac PNG tu ket qua co san:", output.resolve(), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, default=HERE.parent / "Dataset_vowels",
                        help="Thu muc Dataset_vowels co 2 tap train/test")
    parser.add_argument("--output", type=Path, default=HERE / "results",
                        help="Thu muc luu CSV, NPZ, JSON va PNG")
    parser.add_argument("--plots-only", action="store_true",
                        help="Chi ve lai PNG tu ket qua co san; khong chay lai thuat toan")
    args = parser.parse_args()
    dataset, output = args.dataset.resolve(), args.output.resolve()
    try:
        output.mkdir(parents=True, exist_ok=True)
        if args.plots_only:
            replot_from_saved_results(dataset, output)
            return
        print("\n=== BUOC 1-8: FFT goc + Euclidean ===", flush=True)
        run_baseline(dataset, output)
        save_predictions_all_nffts(output)
        print("\n=== BUOC 9-12: 12 cau hinh + LOSO CV tren TRAIN ===", flush=True)
        run_experiment(output, output / "fft_euclidean_experiments")
        print("\n=== Xuat cac bieu do minh hoa them ===", flush=True)
        replot_from_saved_results(dataset, output)
        print("\nHOAN TAT. Kiem tra ket qua tai:", output, flush=True)
    except (OSError, ValueError, RuntimeError, KeyError, IndexError) as error:
        parser.exit(1, f"Loi khi chay BT1: {error}\n")


if __name__ == "__main__":
    main()
