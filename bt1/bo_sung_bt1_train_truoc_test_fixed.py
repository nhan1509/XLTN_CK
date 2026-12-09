"""
BT1 - TRAIN FIRST, FREEZE MODEL, THEN APPLY TO TEST.

Purpose:
  1. Train and compare 12 configurations using TRAIN ONLY.
  2. Save five templates and PCA transforms learned on TRAIN ONLY.
  3. Load the frozen model, THEN process TEST for prediction and plots.
  4. Display TEST on PCA axes fitted using TRAIN (never refit on TEST).

The script processes the ACTUAL Dataset_vowels, and reuses the exact processing,
feature extraction and Euclidean functions in the existing bt1/bt1.py.
It does not overwrite any original BT1 outputs or alter the learning algorithm.

Requirements: pip install numpy scipy matplotlib
Placement: put this file next to bt1.py inside your project's bt1 directory.

Run from project root (Windows PowerShell):
  python bt1/bo_sung_bt1_train_truoc_test.py --dataset Dataset_vowels --output bt1/results --stage train
  python bt1/bo_sung_bt1_train_truoc_test.py --dataset Dataset_vowels --output bt1/results --stage test
  Or use --stage all to run both in the same command.

Results: bt1/results/bo_sung_bt1/

Python >= 3.10.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
LABELS = ("a", "e", "i", "o", "u")
COLORS = ("#1568AB", "#E5A018", "#159A83", "#D65A48", "#9365AE")
THEME = {
    "raw": "#6D8297",
    "selected": "#178F82",
    "corrected": "#1C9A68",
    "regressed": "#D95B4D",
    "both_wrong": "#9A95A5",
    "both_correct": "#3F76AD",
}


def find_main_code():
    """Load the existing bt1.py without changing it.

    This supplement accepts BOTH APIs:
      - newer 12-step bt1.py (discover_dataset/prepare_recording/etc.)
      - older original FFT bt1.py (load_recording/FFT_LENGTHS/etc.)

    The adapter below reproduces the same log/L2 feature transforms and
    leave-one-speaker-out validation as the newer 12-step script.
    """
    file = HERE / "bt1.py"
    if not file.is_file():
        raise FileNotFoundError(
            f"Missing {file}. Put this supplementary script in the bt1 directory "
            "beside your original bt1.py."
        )

    sys.path.insert(0, str(HERE))
    spec = importlib.util.spec_from_file_location("bt1_main_for_supplement", file)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {file}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    new_api = (
        "prepare_recording", "transform_feature", "mode_templates",
        "predict_euclidean", "loso_predict", "class_templates",
        "NFFT_VALUES", "MODES", "DATA_FOLDERS",
    )
    old_api = (
        "load_recording", "predict_vectors", "FFT_LENGTHS", "SPLIT_DIRS",
    )
    if all(hasattr(module, key) for key in new_api):
        if tuple(module.LABELS) != LABELS:
            raise RuntimeError("BT1 must classify five vowels a/e/i/o/u")
        print(f"[Compatibility] Found newer 12-step bt1.py: {file}")
        return module

    if all(hasattr(module, key) for key in old_api):
        if tuple(module.LABELS) != LABELS:
            raise RuntimeError("BT1 must classify five vowels a/e/i/o/u")
        print(f"[Compatibility] Found original BT1 API: {file}")
        print("[Compatibility] Adapt old load_recording/FFT_LENGTHS, without changing bt1.py")

        class LegacyCore:
            DATA_FOLDERS = module.SPLIT_DIRS
            NFFT_VALUES = tuple(module.FFT_LENGTHS)
            MODES = ("raw", "l2", "log", "log_l2")
            LABELS = tuple(module.LABELS)
            prepare_recording = staticmethod(module.load_recording)
            predict_euclidean = staticmethod(module.predict_vectors)

            @staticmethod
            def transform_feature(X, mode):
                if mode not in LegacyCore.MODES:
                    raise ValueError(f"Unsupported feature transform: {mode}")
                X = np.asarray(X, dtype=np.float64)
                if mode in ("log", "log_l2"):
                    X = np.log1p(X)
                if mode in ("l2", "log_l2"):
                    norms = np.linalg.norm(X, axis=1, keepdims=True)
                    X = X / np.maximum(norms, 1e-12)
                return X

            @staticmethod
            def class_templates(X, y):
                return np.stack([X[y == vowel].mean(axis=0) for vowel in LABELS])

            @staticmethod
            def mode_templates(X, y, mode):
                templates = LegacyCore.class_templates(X, y)
                if mode in ("l2", "log_l2"):
                    norms = np.linalg.norm(templates, axis=1, keepdims=True)
                    templates = templates / np.maximum(norms, 1e-12)
                return templates

            @staticmethod
            def loso_predict(X_train, y_train, speakers, mode):
                X = LegacyCore.transform_feature(X_train, mode)
                predictions = np.empty(len(y_train), dtype="<U1")
                distances = np.empty((len(y_train), len(LABELS)), dtype=np.float64)
                for speaker in np.unique(speakers):
                    validation = speakers == speaker
                    training = ~validation
                    templates = LegacyCore.mode_templates(
                        X[training], y_train[training], mode
                    )
                    pred, dist = LegacyCore.predict_euclidean(X[validation], templates)
                    predictions[validation] = pred
                    distances[validation] = dist
                return predictions, distances

        return LegacyCore

    raise RuntimeError(
        "Unrecognized bt1.py version. Missing API for both supported variants. "
        f"Detected source: {file}. Please send the first 180 lines of bt1.py."
    )


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        raise ValueError(f"No data for CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0])
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def save_png(fig, path: Path):
    fig.savefig(path, dpi=190, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def set_plot_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    })


def pca_2d_numpy(X: np.ndarray):
    """PCA on train ONLY, from eigen-decomposition of a 140x140 Gram matrix.

    An exact linear PCA for the nonzero singular directions, requiring only numpy.
    Separate PCA coordinate systems are used for raw and log+L2; neither axes
    nor numerical scatter distances should be compared across panels.
    """
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] < 3:
        raise ValueError("PCA needs a 2D feature matrix with at least 3 rows")
    X0 = X - X.mean(axis=0, keepdims=True)
    gram = X0 @ X0.T
    eigvals, eigvecs = np.linalg.eigh(gram)
    take = np.argsort(eigvals)[::-1][:2]
    largest = np.maximum(eigvals[take], 0)
    coords = eigvecs[:, take] * np.sqrt(largest)[None, :]
    # Orient every axis deterministically for repeatable figures.
    for idx in range(2):
        pivot = int(np.argmax(np.abs(coords[:, idx])))
        if coords[pivot, idx] < 0:
            coords[:, idx] *= -1
    total = float(np.maximum(eigvals, 0).sum())
    explained = largest / total * 100.0 if total else np.zeros(2)
    return coords, explained


def plot_pca_train(raw: np.ndarray, improved: np.ndarray, y_train: np.ndarray,
                   nfft: int, path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.1))
    details = []
    for index, (features, title) in enumerate((
        (raw, "Original FFT magnitude"),
        (improved, "log(1+FFT) + L2"),
    )):
        coords, explained = pca_2d_numpy(features)
        details.append({"mode": "raw" if index == 0 else "log_l2",
                        "pc1_explained_percent": round(float(explained[0]), 4),
                        "pc2_explained_percent": round(float(explained[1]), 4)})
        ax = axes[index]
        for vowel, color in zip(LABELS, COLORS):
            pts = coords[y_train == vowel]
            ax.scatter(pts[:, 0], pts[:, 1], s=32, color=color, alpha=0.64,
                       edgecolors="white", linewidths=0.35,
                       label=f"/{vowel}/ (n={len(pts)})")
            center = pts.mean(axis=0)
            ax.scatter([center[0]], [center[1]], marker="*", s=225,
                       facecolor=color, edgecolor="#1E293B", linewidth=0.9,
                       zorder=5)
        ax.set_title(f"{title}\nPC1={explained[0]:.1f}%, PC2={explained[1]:.1f}%")
        ax.set_xlabel("PC1 (train PCA coordinates)")
        ax.set_ylabel("PC2 (train PCA coordinates)")
        ax.grid(alpha=0.18)
    fig.suptitle(f"Vowel feature distribution, TRAIN only (NFFT={nfft})",
                 fontsize=16, fontweight="bold", y=1.015)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center",
               ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.025))
    fig.text(0.5, -0.066,
             "Each panel uses its own PCA: visual projection only. "
             "The Euclidean classifier still uses all NFFT dimensions.",
             ha="center", fontsize=9, color="#475569")
    fig.tight_layout(rect=(0, 0.045, 1, 0.975))
    save_png(fig, path)
    return details


def prediction_categories(truth: np.ndarray, raw_pred: np.ndarray,
                          selected_pred: np.ndarray):
    categories = []
    for true, before, after in zip(truth, raw_pred, selected_pred, strict=True):
        if before == true and after == true:
            categories.append("both_correct")
        elif before != true and after == true:
            categories.append("corrected")
        elif before == true and after != true:
            categories.append("regressed")
        else:
            categories.append("both_wrong")
    return np.asarray(categories)


def plot_per_speaker(by_speaker: list[dict], nfft: int, mode: str, path: Path):
    names = [r["speaker"] for r in by_speaker]
    old = np.asarray([r["original_correct"] for r in by_speaker])
    new = np.asarray([r["selected_correct"] for r in by_speaker])
    maximum = max(r["total_test_files"] for r in by_speaker)
    xx = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(15.0, 6.2))
    width = 0.37
    b1 = ax.bar(xx-width/2, old, width, color=THEME["raw"], label="Original FFT")
    b2 = ax.bar(xx+width/2, new, width, color=THEME["selected"],
                label="Selected: " + mode)
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.09,
                    f"{int(b.get_height())}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(xx, names, rotation=45, ha="right")
    ax.set_ylim(0, maximum+1.0)
    ax.set_ylabel("Correct test vowels for each speaker")
    ax.set_title(f"Speaker-independent test: original vs improved (NFFT={nfft})",
                 pad=15)
    ax.grid(axis="y", alpha=0.18)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right")
    fig.text(0.5, -0.015, "All test speakers are disjoint from train speakers.",
             ha="center", fontsize=9, color="#475569")
    fig.tight_layout()
    save_png(fig, path)


def plot_transition(counts: Counter, raw_ok: int, selected_ok: int,
                    total: int, path: Path):
    types = ("both_correct", "corrected", "regressed", "both_wrong")
    titles = ("Correct in both", "Wrong -> correct", "Correct -> wrong", "Wrong in both")
    colors = (THEME["both_correct"], THEME["corrected"],
              THEME["regressed"], THEME["both_wrong"])
    values = [int(counts.get(c, 0)) for c in types]
    fig, ax = plt.subplots(figsize=(11.2, 5.8))
    bars = ax.bar(range(4), values, color=colors, width=0.62)
    ax.set_xticks(range(4), titles)
    ax.set_ylim(0, max(values)*1.24+2)
    ax.set_ylabel("Number of test WAVs")
    ax.set_title("How predictions changed after the selected feature transform", pad=16)
    ax.grid(axis="y", alpha=0.18)
    ax.set_axisbelow(True)
    for b, val in zip(bars, values):
        ax.text(b.get_x()+b.get_width()/2, val+0.5, str(val),
                ha="center", fontsize=13, fontweight="bold")
    delta = selected_ok-raw_ok
    fig.text(0.5, 0.005,
             f"Test: {raw_ok}/{total} -> {selected_ok}/{total} correct; net change: {delta:+d} WAVs",
             ha="center", fontsize=11, color="#334155", fontweight="bold")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save_png(fig, path)


def plot_distance_examples(rows: list[dict], mode: str, nfft: int, path: Path):
    corrected = next((r for r in rows if r["change_type"] == "corrected"), None)
    regressed = next((r for r in rows if r["change_type"] == "regressed"), None)
    examples = [row for row in (corrected, regressed) if row is not None]
    if not examples:
        return False
    fig, axes = plt.subplots(len(examples), 2,
                             figsize=(13, 4.1*len(examples)),
                             squeeze=False)
    for ri, row in enumerate(examples):
        for ci, (field, label) in enumerate((
            ("original", "Original FFT"),
            ("selected", f"Selected {mode}"),
        )):
            ax = axes[ri, ci]
            vals = np.asarray([float(row[f"{field}_distance_{v}"])
                               for v in LABELS])
            decision = row[f"{field}_prediction"]
            truth = row["actual"]
            bar_colors = ["#AFC2D0"]*len(LABELS)
            bar_colors[LABELS.index(truth)] = "#1C9A68"
            if decision != truth:
                bar_colors[LABELS.index(decision)] = "#D95B4D"
            bars = ax.bar(LABELS, vals, color=bar_colors, width=0.67)
            for bar, val in zip(bars, vals):
                ax.text(bar.get_x()+bar.get_width()/2,
                        float(val)+max(vals)*0.016, f"{val:.3g}",
                        ha="center", fontsize=9)
            ax.set_ylim(0, max(vals)*1.23+1e-9)
            ax.set_ylabel("Euclidean distance (within this method)")
            ax.set_xlabel("Vowel class")
            ax.set_title(f"{label}: predict /{decision}/, actual /{truth}/")
            ax.grid(axis="y", alpha=0.2)
            ax.set_axisbelow(True)
        basename = row["file"]
        axes[ri, 0].text(0, 1.15, basename,
                         transform=axes[ri, 0].transAxes, fontsize=9,
                         color="#475569", fontweight="bold")
    fig.suptitle(f"Example decisions for TEST WAVs (NFFT={nfft})",
                 fontsize=15, weight="bold", y=1.02)
    fig.text(0.5, 0.003,
             "Green=actual class; red=wrong predicted class. "
             "Raw and transformed distances have different units: do not compare scales.",
             fontsize=9, color="#475569", ha="center")
    fig.tight_layout(rect=(0, 0.028, 1, 0.985), h_pad=3.5)
    save_png(fig, path)
    return True




def scan_split(dataset: Path, split: str, core):
    """List WAVs only in the specified split, without touching the other split."""
    dirname = core.DATA_FOLDERS[split]
    root = dataset / dirname
    if not root.is_dir():
        raise FileNotFoundError(f"Missing dataset folder: {root}")
    dirs = sorted(p for p in root.iterdir() if p.is_dir())
    if not dirs:
        raise ValueError(f"No speakers inside {root}")
    files = []
    for speaker in dirs:
        wavs = sorted(p for p in speaker.iterdir()
                      if p.is_file() and p.suffix.lower() == '.wav')
        if sorted(p.stem.lower() for p in wavs) != sorted(LABELS):
            raise ValueError(f"{speaker} must have five WAVs a,e,i,o,u")
        files.extend(wavs)
    return files, [p.name for p in dirs]


def fit_pca_train(X: np.ndarray):
    """Learn PCA mean and components ONLY from TRAIN.

    Return a linear projector reusable on TEST without fitting anything there.
    """
    X = np.asarray(X, dtype=np.float64)
    center = X.mean(axis=0)
    centered = X - center
    gram = centered @ centered.T
    eigvals, eigvecs = np.linalg.eigh(gram)
    indices = np.argsort(eigvals)[::-1][:2]
    vals = np.maximum(eigvals[indices], 0)
    if np.min(vals) <= 1e-14:
        raise ValueError('Insufficient variance in TRAIN data for 2D PCA')
    components = centered.T @ eigvecs[:, indices] / np.sqrt(vals)[None, :]
    projected = centered @ components
    for k in range(2):
        i = int(np.argmax(np.abs(projected[:, k])))
        if projected[i, k] < 0:
            components[:, k] *= -1
            projected[:, k] *= -1
    total = np.maximum(eigvals, 0).sum()
    explained = (vals / total * 100).astype(float)
    return center, components, explained


def project_with_train_pca(X, center, components):
    return (np.asarray(X, dtype=np.float64) - center) @ components


def plot_test_projection(train_x, train_y, test_x, test_y, test_pred,
                         prototypes, pca_mean, pca_components,
                         explained, title, output):
    """Test is only projected using the TRAIN-fitted PCA transform."""
    train_xy = project_with_train_pca(train_x, pca_mean, pca_components)
    test_xy = project_with_train_pca(test_x, pca_mean, pca_components)
    template_xy = project_with_train_pca(prototypes, pca_mean, pca_components)
    correct = test_pred == test_y
    fig, ax = plt.subplots(figsize=(12.6, 7.4))
    ax.scatter(train_xy[:, 0], train_xy[:, 1], s=12, color='#CBD5E1',
               alpha=0.55, label='TRAIN (reference; PCA fitted here)', zorder=1)
    for vowel, color in zip(LABELS, COLORS):
        group = test_y == vowel
        good = group & correct
        bad = group & ~correct
        ax.scatter(test_xy[good, 0], test_xy[good, 1], color=color, s=55,
                   marker='o', edgecolors='#FFFFFF', linewidths=0.6,
                   alpha=0.93, zorder=3, label=f'TEST /{vowel}/ - correct')
        if np.any(bad):
            ax.scatter(test_xy[bad, 0], test_xy[bad, 1], color=color, s=96,
                       marker='x', linewidths=1.8, zorder=4,
                       label=f'TEST /{vowel}/ - wrong')
    ax.scatter(template_xy[:, 0], template_xy[:, 1], s=380, color='#FFFFFF',
               marker='*', edgecolor='#111827', linewidth=1.2, zorder=5,
               label='Five class templates from TRAIN')
    for vowel, point in zip(LABELS, template_xy):
        ax.text(point[0], point[1], ' '+vowel.upper(), fontsize=12,
                fontweight='bold', color='#0F172A', zorder=6)
    ax.set_xlabel(f'PC1 (learned from TRAIN, {explained[0]:.1f}% variance)')
    ax.set_ylabel(f'PC2 (learned from TRAIN, {explained[1]:.1f}% variance)')
    ax.set_title(title + f' | TEST correct: {int(correct.sum())}/{len(correct)}', pad=15)
    ax.grid(alpha=0.18)
    ax.set_axisbelow(True)
    ax.legend(loc='best', ncol=2, fontsize=8, framealpha=0.90)
    fig.text(0.5, 0.01,
             'TRAIN: learn the five templates and the PCA axes.  '
             'TEST: project and predict using frozen TRAIN results.  '
             'Euclidean classification uses all NFFT coordinates, not PCA 2D.',
             ha='center', fontsize=9, color='#475569')
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save_png(fig, output)
    return test_xy


def read_frozen_model(model_file: Path):
    if not model_file.is_file():
        raise FileNotFoundError(
            f'TRAIN model not found at {model_file}. First execute --stage train'
        )
    with np.load(model_file, allow_pickle=False) as archive:
        return {name: archive[name].copy() for name in archive.files}


def train_stage(dataset: Path, out: Path, core):
    print('[TRAIN 1/3] Read only TRAIN WAVs (do not process TEST).')
    train_paths, speakers = scan_split(dataset, 'train', core)
    train_records = [core.prepare_recording(p, dataset, 'train')
                     for p in train_paths]
    y_train = np.asarray([r.label for r in train_records])
    spk_train = np.asarray([r.speaker for r in train_records])
    print(f'    TRAIN speakers={len(speakers)}, WAVs={len(train_records)}')

    print('[TRAIN 2/3] Evaluate all 12 configurations with leave-one-speaker-out TRAIN-CV.')
    configs = []
    matrices = {}
    priority = {mode: index for index, mode in enumerate(core.MODES)}
    for nfft in core.NFFT_VALUES:
        X_train = np.stack([rec.vectors[nfft] for rec in train_records])
        matrices[nfft] = X_train
        for mode in core.MODES:
            transformed = core.transform_feature(X_train, mode)
            templates = core.mode_templates(transformed, y_train, mode)
            train_predictions, _ = core.predict_euclidean(transformed, templates)
            cv_predictions, _ = core.loso_predict(X_train, y_train, spk_train, mode)
            train_correct = int((train_predictions == y_train).sum())
            cv_correct = int((cv_predictions == y_train).sum())
            configs.append({
                'nfft': nfft, 'mode': mode,
                'train_correct': train_correct, 'train_total': len(y_train),
                'train_accuracy_percent': round(100*train_correct/len(y_train), 6),
                'cv_correct': cv_correct, 'cv_total': len(y_train),
                'cv_accuracy_percent': round(100*cv_correct/len(y_train), 6),
            })
    selected = min(configs,
                   key=lambda c: (-c['cv_correct'], c['nfft'], priority[c['mode']]))
    nfft = selected['nfft']
    mode = selected['mode']
    print(f"    Selected by TRAIN-CV only: NFFT={nfft}, mode={mode}, "
          f"CV={selected['cv_correct']}/{selected['cv_total']}")

    print('[TRAIN 3/3] Fit templates and PCA on all TRAIN, freeze and save model.')
    raw_train = matrices[nfft]
    improved_train = core.transform_feature(raw_train, mode)
    raw_templates = core.class_templates(raw_train, y_train)
    selected_templates = core.mode_templates(improved_train, y_train, mode)
    pca_raw_mean, pca_raw_components, raw_explained = fit_pca_train(raw_train)
    pca_new_mean, pca_new_components, improved_explained = fit_pca_train(improved_train)

    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / '04_train_cv_configs.csv', configs)
    model_path = out / '00_model_trained_on_train_only.npz'
    np.savez_compressed(
        model_path,
        nfft=np.asarray(nfft), mode=np.asarray(mode),
        labels=np.asarray(LABELS), speakers_train=np.asarray(speakers),
        raw_templates=raw_templates, selected_templates=selected_templates,
        train_raw=raw_train, train_transformed=improved_train,
        y_train=y_train,
        pca_raw_mean=pca_raw_mean, pca_raw_components=pca_raw_components,
        pca_selected_mean=pca_new_mean, pca_selected_components=pca_new_components,
        pca_raw_explained=raw_explained,
        pca_selected_explained=improved_explained,
    )
    plot_pca_train(raw_train, improved_train, y_train, nfft,
                   out / '01_pca_before_after.png')
    (out / '00_train_summary.json').write_text(json.dumps({
        'source': 'TRAIN WAVs only', 'train_speakers': len(speakers),
        'train_files': len(train_paths), 'selected_by': 'TRAIN speaker-level LOSO CV',
        'selected': selected,
        'trained_model_file': model_path.name,
        'test_files_processed_during_training': 0,
        'pca_fitted_using': 'TRAIN only',
    }, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'    Saved frozen TRAIN model: {model_path}')
    return model_path


def test_stage(dataset: Path, out: Path, core):
    print('[TEST 1/3] Load existing frozen TRAIN model (NO retraining).')
    model = read_frozen_model(out / '00_model_trained_on_train_only.npz')
    nfft = int(model['nfft'])
    mode = str(model['mode'])
    train_speakers = set(model['speakers_train'].tolist())

    print('[TEST 2/3] Now read TEST WAVs and apply trained templates.')
    test_paths, test_speakers = scan_split(dataset, 'test', core)
    if not train_speakers.isdisjoint(test_speakers):
        raise ValueError('Train/test have overlapping speaker identities')
    test_records = [core.prepare_recording(p, dataset, 'test')
                    for p in test_paths]
    X_test = np.stack([r.vectors[nfft] for r in test_records])
    y_test = np.asarray([r.label for r in test_records])
    speakers_test = np.asarray([r.speaker for r in test_records])
    x_selected_test = core.transform_feature(X_test, mode)
    raw_pred, raw_distances = core.predict_euclidean(X_test, model['raw_templates'])
    selected_pred, selected_distances = core.predict_euclidean(
        x_selected_test, model['selected_templates'])
    # Labels are used only for evaluation; they did not inform the TRAIN model.
    categories = prediction_categories(y_test, raw_pred, selected_pred)

    rows = []
    for i, rec in enumerate(test_records):
        row = {
            'file': rec.relative_path, 'speaker': rec.speaker,
            'actual': str(y_test[i]),
            'original_prediction': str(raw_pred[i]),
            'original_correct': int(raw_pred[i] == y_test[i]),
            'selected_prediction': str(selected_pred[i]),
            'selected_correct': int(selected_pred[i] == y_test[i]),
            'change_type': str(categories[i]),
        }
        for k, vowel in enumerate(LABELS):
            row[f'original_distance_{vowel}'] = round(float(raw_distances[i, k]), 10)
            row[f'selected_distance_{vowel}'] = round(float(selected_distances[i, k]), 10)
        rows.append(row)

    print('[TEST 3/3] Generate projections using TRAIN PCA and test result figures.')
    test_total = len(rows)
    raw_correct = int((raw_pred == y_test).sum())
    selected_correct = int((selected_pred == y_test).sum())
    counts = Counter(categories)
    speaker_rows = []
    for speaker in sorted(test_speakers):
        subset = [row for row in rows if row['speaker'] == speaker]
        old_correct = sum(r['original_correct'] for r in subset)
        new_correct = sum(r['selected_correct'] for r in subset)
        speaker_rows.append({
            'speaker': speaker, 'total_test_files': len(subset),
            'original_correct': old_correct, 'selected_correct': new_correct,
            'original_accuracy_percent': round(100*old_correct/len(subset), 6),
            'selected_accuracy_percent': round(100*new_correct/len(subset), 6),
            'newly_correct': sum(r['change_type'] == 'corrected' for r in subset),
            'newly_wrong': sum(r['change_type'] == 'regressed' for r in subset),
            'net_correct_gain': new_correct-old_correct,
        })
    write_csv(out / '01_accuracy_per_test_speaker.csv', speaker_rows)
    write_csv(out / '02_full_test_prediction_comparison.csv', rows)
    changed = [r for r in rows if r['change_type'] in ('corrected', 'regressed')]
    if changed:
        write_csv(out / '03_files_corrected_or_regressed.csv', changed)
    plot_per_speaker(speaker_rows, nfft, mode, out/'02_accuracy_by_test_speaker.png')
    plot_transition(counts, raw_correct, selected_correct, test_total,
                    out/'03_prediction_transitions.png')
    plot_distance_examples(changed, mode, nfft, out/'04_euclidean_distance_examples.png')

    raw_pca_test = plot_test_projection(
        model['train_raw'], model['y_train'], X_test, y_test, raw_pred,
        model['raw_templates'], model['pca_raw_mean'], model['pca_raw_components'],
        model['pca_raw_explained'], 'Original FFT: TEST projected with TRAIN PCA',
        out/'05_fft_goc_test_theo_train_pca.png',
    )
    improved_pca_test = plot_test_projection(
        model['train_transformed'], model['y_train'], x_selected_test, y_test,
        selected_pred, model['selected_templates'],
        model['pca_selected_mean'], model['pca_selected_components'],
        model['pca_selected_explained'], f'{mode}: TEST projected with TRAIN PCA',
        out/'06_cai_tien_test_theo_train_pca.png',
    )
    write_csv(out/'07_test_points_pca_train_fit.csv', [
        {'file': r['file'], 'speaker': r['speaker'], 'actual': r['actual'],
         'raw_prediction': r['original_prediction'], 'raw_correct': r['original_correct'],
         'raw_pc1': round(float(raw_pca_test[i, 0]), 9),
         'raw_pc2': round(float(raw_pca_test[i, 1]), 9),
         'selected_prediction': r['selected_prediction'],
         'selected_correct': r['selected_correct'],
         'selected_pc1': round(float(improved_pca_test[i, 0]), 9),
         'selected_pc2': round(float(improved_pca_test[i, 1]), 9)}
        for i, r in enumerate(rows)
    ])

    summary = {
        'workflow': 'TRAIN: fit 5 templates + PCA, select via TRAIN-CV, save model. '
                    'TEST: load model, transform, predict, then score.',
        'train_speakers': len(train_speakers),
        'train_files': len(model['y_train']),
        'test_speakers': len(test_speakers), 'test_files': test_total,
        'selected_nfft': nfft, 'selected_feature_mode': mode,
        'train_cv_selected_config': json.loads(
            (out/'00_train_summary.json').read_text(encoding='utf-8'))['selected'],
        'test_used_to_select_configuration': False,
        'test_used_to_train_templates': False,
        'test_used_to_fit_pca': False,
        'raw_correct': raw_correct, 'selected_correct': selected_correct,
        'raw_test_accuracy_percent': round(100*raw_correct/test_total, 6),
        'selected_test_accuracy_percent': round(100*selected_correct/test_total, 6),
        'corrected': int(counts['corrected']),
        'regressed': int(counts['regressed']),
        'note': 'PCA 2D is visualization only; classification uses all NFFT dimensions.'
    }
    (out/'05_supplement_summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(f'    Original FFT TEST: {raw_correct}/{test_total}')
    print(f'    Improved TEST:     {selected_correct}/{test_total}')
    print(f"    Corrected {counts['corrected']} / regressed {counts['regressed']}")
    return summary


def main():
    parser = argparse.ArgumentParser(
        description='BT1 supplementary figures: TRAIN first, freeze model, TEST after')
    parser.add_argument('--dataset', type=Path,
                        default=HERE.parent/'Dataset_vowels')
    parser.add_argument('--output', type=Path,
                        default=HERE/'results')
    parser.add_argument('--stage', choices=('train', 'test', 'all'), default='all',
                        help='Use train then test as two separate commands, or all')
    args = parser.parse_args()
    dataset = args.dataset.resolve()
    out = args.output.resolve()/'bo_sung_bt1'
    out.mkdir(parents=True, exist_ok=True)
    set_plot_style()
    core = find_main_code()
    if args.stage in ('train', 'all'):
        train_stage(dataset, out, core)
    if args.stage in ('test', 'all'):
        test_stage(dataset, out, core)
    print('DONE:', out)


if __name__ == '__main__':
    main()
