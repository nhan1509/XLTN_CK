import csv
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix

from vowel_features import HOP_LENGTH, SAMPLE_RATE
from vowel_models import VOWELS, VowelModels


LABELS = [f'/{vowel}/' for vowel in VOWELS]


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_confusion(path: Path, matrix: np.ndarray, accuracy: float, best: np.ndarray, confused: np.ndarray) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    fig, ax = plt.subplots(figsize=(6.6, 5.9), layout='constrained')
    image = ax.imshow(matrix, cmap='Blues', vmin=0, vmax=matrix.sum(axis=1).max())
    ax.set(xticks=range(len(LABELS)), yticks=range(len(LABELS)), xticklabels=LABELS, yticklabels=LABELS,
           xlabel='Nhãn dự đoán', ylabel='Nhãn thật', title=f'Ma trận nhầm lẫn · Accuracy {accuracy:.2%}')
    for row, col in np.ndindex(matrix.shape):
        count = matrix[row, col]
        color = 'white' if count > image.norm.vmax * 0.60 else '#172638'
        ax.text(col, row, str(count), ha='center', va='center', color=color, fontsize=12)
    for indices, color in [(best, '#21af78'), (confused, '#ee7034')]:
        for row, col in indices:
            ax.add_patch(Rectangle((col - .46, row - .46), .92, .92, fill=False, edgecolor=color, linewidth=2.4))
    legend = 'Viền xanh lá: đúng nhiều nhất'
    if len(confused):
        legend += '   |   Viền cam: cặp nhầm nhiều nhất'
    fig.supxlabel(legend, fontsize=9)
    fig.colorbar(image, ax=ax, label='Số file', shrink=.84)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_em(output: Path, model: VowelModels) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    fig, axes = plt.subplots(2, 3, figsize=(11, 6), layout='constrained')
    rows = []
    for vowel, ax in zip(VOWELS, axes.flat):
        history = list(model.models[vowel].monitor_.history)
        iterations = range(1, len(history) + 1)
        ax.plot(iterations, history, '-o', markersize=2.8, color='#245a98')
        ax.set_title(f'HMM /{vowel}/ · {len(history)} vòng')
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.ticklabel_format(axis='y', style='plain', useOffset=False)
        ax.grid(alpha=.22)
        rows.extend({'nguyen_am': f'/{vowel}/', 'vong_em': i, 'log_likelihood': score}
                    for i, score in enumerate(history, 1))
    axes.flat[-1].set_visible(False)
    fig.suptitle('Log-likelihood khi huấn luyện lại năm HMM trên tập train')
    fig.supxlabel('Vòng EM')
    fig.supylabel('Log-likelihood của các chuỗi train')
    fig.savefig(output / 'em_log_likelihood.png', dpi=180)
    plt.close(fig)
    write_csv(output / 'em_log_likelihood.csv', rows)


def plot_posterior(path: Path, model: VowelModels, sample) -> None:
    import matplotlib.pyplot as plt

    prediction, _ = model.predict(sample.features)
    hmm = model.models[prediction]
    posterior = hmm.predict_proba(model.transform(sample.features))
    step_ms = HOP_LENGTH * 1_000 / SAMPLE_RATE
    states = hmm.n_components
    fig, ax = plt.subplots(figsize=(8.6, 4.2), layout='constrained')
    image = ax.imshow(posterior.T, origin='lower', aspect='auto', interpolation='nearest', cmap='viridis',
                      vmin=0, vmax=1, extent=(-step_ms / 2, (len(posterior) - .5) * step_ms, .5, states + .5))
    ax.set(yticks=range(1, states + 1), ylabel='Trạng thái HMM', xlabel='Thời gian trong vùng giữa (ms)',
           title=f'Xác suất trạng thái · {sample.name} · Thật /{sample.label}/ · Dự đoán /{prediction}/')
    ax.set_xlim(0, (len(posterior) - .5) * step_ms)
    fig.colorbar(image, ax=ax, label='Xác suất hậu nghiệm')
    fig.savefig(path, dpi=180)
    plt.close(fig)


def write_report(output: Path, model: VowelModels, sample, rows: list[dict],
                 validation_correct: int, validation_total: int) -> None:
    import matplotlib

    matplotlib.use('Agg')
    matrix = confusion_matrix([row['nhan_that'] for row in rows], [row['nhan_du_doan'] for row in rows], labels=LABELS)
    diagonal = matrix.diagonal()
    best_labels = np.flatnonzero(diagonal == diagonal.max())
    best = np.column_stack((best_labels, best_labels))
    errors = matrix.copy()
    np.fill_diagonal(errors, 0)
    most_confused = np.argwhere((errors == errors.max()) & (errors > 0))
    correct = int(diagonal.sum())
    accuracy = correct / len(rows)
    write_csv(output / 'confusion_matrix.csv', [
        {'nhan_that': label, **dict(zip(LABELS, row)), 'tong': row.sum()}
        for label, row in zip(LABELS, matrix)
    ])
    summary = {
        'cau_hinh_chon': asdict(model.config),
        'validation': {'dung': validation_correct, 'tong': validation_total,
                       'accuracy_pct': 100 * validation_correct / validation_total},
        'test': {'dung': correct, 'tong': len(rows), 'accuracy_pct': 100 * accuracy},
        'dung_theo_nguyen_am': {label: int(count) for label, count in zip(LABELS, diagonal)},
        'nguyen_am_dung_nhieu_nhat': [LABELS[index] for index in best_labels],
        'cap_nham_nhieu_nhat': [
            {'nhan_that': LABELS[row], 'nhan_du_doan': LABELS[col], 'so_file': int(matrix[row, col])}
            for row, col in most_confused
        ],
        'so_vong_em': {f'/{v}/': len(model.models[v].monitor_.history) for v in VOWELS},
        'file_mau_heatmap': sample.name,
    }
    (output / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    plot_confusion(output / 'confusion_matrix.png', matrix, accuracy, best, most_confused)
    plot_em(output, model)
    plot_posterior(output / 'state_posterior.png', model, sample)
