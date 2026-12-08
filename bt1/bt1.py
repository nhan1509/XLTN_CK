"""BT1: vowel recognition using mean FFT magnitudes and Euclidean distance.

Run from the project root:
    python bai1/bt1.py --dataset Dataset_vowels --output bai1/results

The three required FFT lengths use the same 25 ms frames and the same input
split. The script never moves speakers or chooses preprocessing from test
results. Its default preprocessing settings are explicit implementation
choices, not claims that the assignment prescribes these exact settings.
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
    frequency = np.arange(n_fft // 2 + 1) * SAMPLE_RATE / n_fft
    fig, ax = plt.subplots(figsize=(10, 5.4), layout="constrained")
    for label, color, template in zip(LABELS, COLORS, templates, strict=True):
        ax.plot(frequency, template[:len(frequency)], color=color, label=f"/{label}/", lw=1.3)
    ax.set(xlabel="Frequency (Hz)", ylabel="Mean FFT magnitude (linear)",
           title=f"Five vowel templates | NFFT = {n_fft}\n"
                 "Only 0-8 kHz is displayed; all N bins are stored and used for recognition",
           xlim=(0, SAMPLE_RATE / 2))
    ax.grid(alpha=0.20)
    ax.legend(title="Vowel", ncol=5)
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
    ax.set(xticks=range(5), yticks=range(5), xticklabels=[f"/{v}/" for v in LABELS],
           yticklabels=[f"/{v}/" for v in LABELS], xlabel="Predicted vowel", ylabel="True vowel",
           title=f"Confusion matrix | NFFT = {n_fft} | {correct}/{total} = {100 * correct / total:.2f}%")
    if errors_by_vowel.max() > 0:
        for index in most_misrecognized:
            tick = ax.get_yticklabels()[int(index)]
            tick.set_color("#7b3294")
            tick.set_weight("bold")
    fig.colorbar(image, ax=ax, label="Number of test files", shrink=0.77)
    fig.supxlabel("Green border: largest correct count | Orange: largest ordered-pair error count\n"
                  "Purple label: most errors summed across the row. All ties are shown.\n"
                  "NFFT: highest observed test accuracy among required settings (ties: smaller NFFT).",
                  fontsize=9)
    finish_figure(fig, output / "confusion_matrix_best.png")


def run(dataset: Path, output: Path) -> dict:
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
            rows.append({"file": item.relative_path, "speaker": item.speaker,
                         "true_label": item.label, "predicted_label": str(guess),
                         "correct": int(item.label == guess),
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
            "note": "Use the dataset train/test folders as the authoritative split, as requested by the user. Speaker and file counts are derived from those folders.",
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, default=HERE.parent / "Dataset_vowels",
                        help="Dataset root containing the two supplied split folders.")
    parser.add_argument("--output", type=Path, default=HERE / "results")
    args = parser.parse_args()
    try:
        run(args.dataset.resolve(), args.output.resolve())
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
