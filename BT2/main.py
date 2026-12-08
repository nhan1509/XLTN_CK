"""Recognize isolated vowels using 13 MFCCs and Euclidean template matching."""

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import librosa
import matplotlib
import numpy as np
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


ROOT = Path(__file__).resolve().parent
LABELS = ("a", "e", "i", "o", "u")
CLUSTERS = (2, 3, 4, 5)
N_MFCC = 13
SAMPLE_RATE = 16000
WINDOW = 400  # 25 ms
HOP = 160  # 10 ms
N_FFT = 512
SEED = 42
COLORS = dict(zip(LABELS, ("#2260a2", "#aa4b00", "#117758", "#7546a4", "#bb2c64")))


@dataclass
class Recording:
    path: Path
    speaker: str
    label: str
    frames: np.ndarray
    mean: np.ndarray
    voiced: tuple[int, int]
    stable: tuple[int, int]


def segment(signal):
    """Keep the dominant continuous RMS region and its middle third."""
    if len(signal) == 0:
        raise ValueError("Recording is empty")
    padded = np.pad(signal, WINDOW // 2)
    frames = librosa.util.frame(padded, frame_length=WINDOW, hop_length=HOP)
    rms = np.sqrt(np.mean(frames ** 2, axis=0))
    peak = float(np.max(rms))
    if peak <= 1e-7:
        raise ValueError("Recording is silent")
    noise = float(np.quantile(rms, 0.1))
    threshold = min(peak * 0.25, max(peak * 10 ** (-30 / 20), 3 * noise))
    active = np.flatnonzero(rms >= threshold)
    # Bridge at most two quiet hops within a vowel. A separated noise burst
    # must compete with the vowel as its own region rather than extend its end.
    regions = np.split(active, np.flatnonzero(np.diff(active) > 3) + 1)
    dominant = max(regions, key=lambda region: float(np.sum(rms[region] ** 2)))
    first, last = dominant[0], dominant[-1]
    start = max(0, int(first) * HOP - WINDOW // 2)
    end = min(len(signal), int(last) * HOP + WINDOW // 2)
    third = (end - start) // 3
    return (start, end), (start + third, end - third)


def load_split(folder):
    if not folder.is_dir():
        raise ValueError(f"Dataset split not found: {folder}")
    recordings = []
    for path in sorted(folder.glob("*/*")):
        if path.suffix.lower() != ".wav":
            continue
        label = path.stem.lower()
        if label not in LABELS:
            raise ValueError(f"Unexpected vowel label: {path}")
        signal, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)
        try:
            voiced, stable = segment(signal)
        except ValueError as error:
            raise ValueError(f"{path}: {error}") from error
        chunk = signal[slice(*stable)]
        # With center=False, padding here guarantees one frame for a short vowel.
        if len(chunk) < N_FFT:
            chunk = np.pad(chunk, (0, N_FFT - len(chunk)))
        frames = librosa.feature.mfcc(
            y=chunk, sr=SAMPLE_RATE, n_mfcc=N_MFCC, n_fft=N_FFT,
            win_length=WINDOW, hop_length=HOP, center=False, n_mels=40,
        ).T
        recordings.append(Recording(
            path, path.parent.name, label, frames, frames.mean(axis=0), voiced, stable,
        ))
    if set(record.label for record in recordings) != set(LABELS):
        raise ValueError(f"Expected all five vowel labels in {folder}")
    return recordings


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def euclidean_distances(templates, vector):
    differences = templates - vector
    return np.sqrt(np.sum(differences ** 2, axis=1))


def evaluate(test, centers, output):
    output.mkdir(parents=True, exist_ok=True)
    templates = np.vstack([centers[label] for label in LABELS])
    template_labels = [label for label in LABELS for _ in centers[label]]
    matrix = np.zeros((len(LABELS), len(LABELS)), dtype=int)
    predictions = []
    for record in test:
        distances = euclidean_distances(templates, record.mean)
        nearest = int(np.argmin(distances))
        predicted = template_labels[nearest]
        matrix[LABELS.index(record.label), LABELS.index(predicted)] += 1
        predictions.append((record.speaker, record.path.name, record.label,
                            predicted, int(predicted == record.label), float(distances[nearest])))
    write_csv(output / "predictions.csv",
              ("speaker", "file", "actual", "predicted", "correct", "distance"), predictions)
    write_csv(output / "confusion_matrix.csv", ("actual / predicted", *LABELS),
              [(label, *row) for label, row in zip(LABELS, matrix)])
    write_csv(output / "templates.csv", ("label", "template", *(f"mfcc_{i}" for i in range(N_MFCC))),
              [(label, i, *vector) for label in LABELS
               for i, vector in enumerate(centers[label], start=1)])
    return int(np.trace(matrix)), matrix, predictions


def save_plot(figure, path):
    figure.savefig(path, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def plot_comparison(output, results, test_count):
    fig, ax = plt.subplots(figsize=(8, 4.3), layout="constrained")
    names = ["Cơ bản", *(f"K = {k}" for k in CLUSTERS)]
    bars = ax.bar(names, [100 * correct / test_count for correct in results],
                  color=["#2260a2", *["#117758"] * len(CLUSTERS)])
    ax.bar_label(bars, labels=[f"{n}/{test_count}" for n in results], padding=4)
    ax.set(ylim=(0, 110), ylabel="Độ chính xác (%)", title="So sánh hai stage trên cùng tập kiểm thử")
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.2)
    save_plot(fig, output / "accuracy.png")


def plot_confusions(output, basic_matrix, advanced_matrix, best_k):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    maximum = max(basic_matrix.max(), advanced_matrix.max())
    for ax, matrix, title in zip(axes, (basic_matrix, advanced_matrix),
                                 ("Cơ bản", f"Nâng cao · K = {best_k}")):
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=maximum)
        ax.set(xticks=range(5), yticks=range(5), xticklabels=LABELS, yticklabels=LABELS,
               xlabel="Nhãn dự đoán", ylabel="Nhãn thật", title=title)
        errors = matrix.copy()
        np.fill_diagonal(errors, 0)
        for row, col in np.ndindex(matrix.shape):
            count = matrix[row, col]
            best_correct = row == col and count == np.diag(matrix).max() and count > 0
            worst_error = row != col and count == errors.max() and count > 0
            color = "#117758" if best_correct else "#c34c00"
            if best_correct or worst_error:
                ax.add_patch(plt.Rectangle((col - .46, row - .46), .92, .92,
                                           fill=False, edgecolor=color, linewidth=2))
            ax.text(col, row, count, ha="center", va="center",
                    color="white" if count > maximum * .55 else "#111827")
    save_plot(fig, output / "confusion_comparison.png")


def plot_features(output, train, basic, advanced, best_k):
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    for label in LABELS:
        ax.plot(range(N_MFCC), basic[label][0], marker="o", markersize=3,
                color=COLORS[label], label=f"/{label}/")
    ax.set(xticks=range(N_MFCC), xlabel="Chỉ số hệ số MFCC", ylabel="Giá trị",
           title="Năm vector MFCC đại diện từ tập huấn luyện")
    ax.legend(ncol=5)
    ax.grid(alpha=0.2)
    save_plot(fig, output / "basic" / "mfcc_templates.png")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharex=True, sharey=True,
                             layout="constrained")
    for label in LABELS:
        group = [record for record in train if record.label == label]
        means = np.stack([record.mean for record in group])
        frames = np.vstack([record.frames for record in group])
        for ax, data, templates in zip(axes, (means, frames), (basic, advanced)):
            ax.scatter(data[:, 1], data[:, 2], color=COLORS[label],
                       alpha=.35, s=10, label=f"/{label}/")
            ax.scatter(templates[label][:, 1], templates[label][:, 2],
                       color=COLORS[label], marker="X", s=100, edgecolors="black", linewidths=.6)
    for ax, title in zip(axes, ("Cơ bản · mỗi điểm là một bản ghi",
                                f"Nâng cao · mỗi điểm là một khung (K = {best_k})")):
        ax.set(title=title, xlabel="MFCC[1]", ylabel="MFCC[2]")
        ax.grid(alpha=.2)
    axes[0].legend(ncol=5, loc="upper center", fontsize=8)
    fig.suptitle("Hai chiều MFCC gốc · dấu X là mẫu hoặc tâm cụm")
    save_plot(fig, output / "mfcc_2d.png")


def plot_inertia(output, diagnostics):
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    for label in LABELS:
        points = [row for row in diagnostics if row[1] == label]
        ax.plot([row[0] for row in points], [row[4] / row[2] for row in points],
                marker="o", color=COLORS[label], label=f"/{label}/")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set(xlabel="Số tâm mỗi nguyên âm (K)", ylabel="Inertia trên mỗi khung",
           title="Độ phân tán quanh tâm K-means trên tập huấn luyện")
    ax.legend(ncol=5)
    ax.grid(alpha=.2)
    save_plot(fig, output / "advanced" / "inertia_by_k.png")


def plot_segmentation(output, record):
    signal, _ = librosa.load(record.path, sr=SAMPLE_RATE, mono=True)
    fig, ax = plt.subplots(figsize=(8, 3), layout="constrained")
    ax.plot(np.arange(len(signal)) / SAMPLE_RATE, signal, color="#2260a2", lw=.75)
    ax.axvspan(*(np.array(record.voiced) / SAMPLE_RATE), color="#2260a2", alpha=.12,
               label="Đoạn nguyên âm")
    ax.axvspan(*(np.array(record.stable) / SAMPLE_RATE), color="#117758", alpha=.25,
               label="1/3 giữa dùng để trích MFCC")
    ax.set(xlabel="Thời gian (giây)", ylabel="Biên độ",
           title=f"Tách đoạn và giữ vùng giữa · {record.speaker}/{record.path.name}")
    ax.legend(loc="upper right")
    save_plot(fig, output / "segmentation.png")


def plot_distance_example(output, record, basic, advanced, best_k):
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2), sharey=True, layout="constrained")
    for ax, centers, title in zip(
        axes, (basic, advanced), ("Cơ bản · 1 mẫu mỗi nhãn", f"Nâng cao · {best_k} tâm mỗi nhãn"),
    ):
        minimum = [euclidean_distances(centers[label], record.mean).min() for label in LABELS]
        winner = int(np.argmin(minimum))
        colors = ["#aebdca"] * len(LABELS)
        colors[winner] = "#117758" if LABELS[winner] == record.label else "#bd5025"
        bars = ax.bar([f"/{label}/" for label in LABELS], minimum, color=colors)
        ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=9)
        ax.set(title=title, xlabel=f"Nhãn dự đoán /{LABELS[winner]}/")
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Khoảng cách Euclidean nhỏ nhất")
    axes[0].set_ylim(0, max(ax.get_ylim()[1] for ax in axes) * 1.14)
    fig.suptitle(f"{record.speaker}/{record.path.name} · nhãn thật /{record.label}/")
    save_plot(fig, output / "distance_33MHP_o.png")


def run(dataset, output):
    output.mkdir(parents=True, exist_ok=True)
    train = load_split(dataset / "NguyenAmHuanLuyen-16k")
    test = load_split(dataset / "NguyenAmKiemThu-16k")
    train_speakers = {record.speaker for record in train}
    test_speakers = {record.speaker for record in test}
    if train_speakers & test_speakers:
        raise ValueError(f"Speakers occur in both splits: {sorted(train_speakers & test_speakers)}")
    print(f"Train: {len(train)} WAV / {len(train_speakers)} speakers. "
          f"Test: {len(test)} WAV / {len(test_speakers)} speakers.", flush=True)

    means = {label: np.stack([r.mean for r in train if r.label == label]) for label in LABELS}
    basic = {label: means[label].mean(axis=0, keepdims=True) for label in LABELS}
    basic_correct, basic_matrix, basic_predictions = evaluate(test, basic, output / "basic")
    train_frames = {label: np.vstack([r.frames for r in train if r.label == label]) for label in LABELS}

    advanced = {}
    diagnostics = []
    with threadpool_limits(limits=1):
        for k in CLUSTERS:
            centers = {}
            for label in LABELS:
                frames = train_frames[label]
                model = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(frames)
                centers[label] = model.cluster_centers_
                diagnostics.append((k, label, len(frames), model.n_iter_, model.inertia_))
            result = evaluate(test, centers, output / "advanced" / f"k{k}")
            advanced[k] = (centers, *result)
    best_k = max(CLUSTERS, key=lambda k: advanced[k][1])
    best_centers, best_correct, best_matrix, best_predictions = advanced[best_k]

    rows = [("basic", "", basic_correct), *(("advanced", k, advanced[k][1]) for k in CLUSTERS)]
    write_csv(output / "accuracy.csv",
              ("stage", "k", "correct", "total", "accuracy_pct", "delta_pp_vs_basic", "best_advanced"),
              [(stage, k, correct, len(test), f"{100 * correct / len(test):.4f}",
                f"{100 * (correct - basic_correct) / len(test):+.4f}", int(k == best_k))
               for stage, k, correct in rows])
    write_csv(output / "advanced" / "kmeans_diagnostics.csv",
              ("k", "label", "training_frames", "iterations", "inertia"), diagnostics)
    write_csv(output / "best_vs_basic.csv",
              ("speaker", "file", "actual", "basic_predicted", "best_advanced_predicted",
               "basic_correct", "best_advanced_correct"),
              [(a[0], a[1], a[2], a[3], b[3], a[4], b[4])
               for a, b in zip(basic_predictions, best_predictions)])
    plot_comparison(output, [row[2] for row in rows], len(test))
    plot_confusions(output, basic_matrix, best_matrix, best_k)
    plot_features(output, train, basic, best_centers, best_k)
    plot_inertia(output, diagnostics)
    plot_segmentation(output, test[0])
    example = next((record for record in test if (record.speaker, record.label) == ("33MHP", "o")), None)
    if example is not None:
        plot_distance_example(output, example, basic, best_centers, best_k)

    for stage, k, correct in rows:
        print(f"{stage:8} {str(k):>2}  {correct:>3}/{len(test)}  {100 * correct / len(test):6.2f}%")
    print(f"Best advanced: K={best_k}, {best_correct - basic_correct:+d} correct vs basic")
    print("Results saved to the output directory.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT.parent / "Dataset_vowels",
                        help="Folder containing the training and test splits")
    parser.add_argument("--output", type=Path, default=ROOT / "ket_qua",
                        help="Directory for predictions, metrics and figures")
    args = parser.parse_args()
    run(args.data, args.output)
