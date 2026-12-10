"""Static visuals exported by the BT4 command line."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from matplotlib.ticker import MaxNLocator
import numpy as np


COLORS = ("#165d85", "#a8511e", "#217258", "#7451a4", "#ad315a", "#536478")


def save(fig, filename):
    fig.savefig(filename, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def selection(rows, filename):
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    for mixtures, color in zip((1, 2, 3), COLORS):
        selected = [row for row in rows if row[2] == mixtures]
        if not selected:
            continue
        ax.plot([r[1] for r in selected], [100 * r[-1] for r in selected],
                marker="o", color=color, label=f"{mixtures} Gaussian / trạng thái")
    ax.set(title="Chọn cấu hình trên validation theo người nói",
           xlabel="Số trạng thái", ylabel="Độ chính xác (%)", ylim=(0, 103))
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(alpha=.2)
    ax.legend()
    save(fig, filename)


def confusion(matrix, ids, filename, title):
    fig, ax = plt.subplots(figsize=(10, 9), layout="constrained")
    im = ax.imshow(matrix, cmap="Blues", interpolation="nearest")
    ticks = range(len(ids))
    ax.set(title=title + " · ma trận nhầm lẫn", xlabel="Mã từ dự đoán", ylabel="Mã từ thật",
           xticks=ticks, yticks=ticks, xticklabels=ids, yticklabels=ids)
    ax.tick_params(labelsize=6)
    ax.tick_params(axis="x", labelrotation=90)
    fig.colorbar(im, ax=ax, shrink=.72, label="Số bản ghi")
    save(fig, filename)


def viterbi(examples, filename, hop_seconds, title):
    fig, axes = plt.subplots(len(examples), 1, figsize=(8, 1.8 * len(examples)),
                             squeeze=False, layout="constrained")
    for ax, (path, actual, predicted, states, frames) in zip(axes[:, 0], examples):
        t = frames * hop_seconds
        ax.step(t, states, where="post", color=COLORS[0])
        ax.set(ylabel="Trạng thái", title=f"{path}   |   Thật: {actual}   |   Đoán: {predicted}")
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(alpha=.2)
    axes[-1, 0].set_xlabel("Thời gian tương đối theo bước khung (giây)")
    fig.suptitle(f"{title} · đường đi Viterbi của mô hình dự đoán")
    save(fig, filename)


def em(models, words, output):
    entries = list(models.items())
    for offset in range(0, len(entries), 13):
        fig, axes = plt.subplots(4, 4, figsize=(12, 9.5), layout="constrained")
        batch = entries[offset:offset + 13]
        for ax, (label, model) in zip(axes.flat, batch):
            history = list(model.monitor_.history)
            ax.plot(range(1, len(history) + 1), history, ".-", color=COLORS[0], ms=3)
            ax.set_title(f"{label} · {words[label]}")
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.grid(alpha=.15)
        for ax in list(axes.flat)[len(batch):]:
            ax.set_axis_off()
        fig.suptitle("Hội tụ EM trên tập huấn luyện đầy đủ")
        fig.supxlabel("Vòng lặp")
        fig.supylabel("Log-likelihood")
        save(fig, output / f"em_{batch[0][0]}_{batch[-1][0]}.png")


def emission_snapshots(model, word, filename):
    state = model.n_components // 2
    snapshots = model.snapshots
    steps = sorted({0, len(snapshots) // 2, len(snapshots) - 1})
    fig, axes = plt.subplots(1, len(steps), figsize=(4 * len(steps), 3.9),
                             squeeze=False, sharex=True, sharey=True, layout="constrained")
    limits = []
    for index in steps:
        means, variances, _ = snapshots[index]
        center = means[state, :, 1:3]
        spread = 2 * np.sqrt(variances[state, :, 1:3])
        limits.extend([center - spread, center + spread])
    lo, hi = np.vstack(limits).min(axis=0), np.vstack(limits).max(axis=0)
    padding = (hi - lo) * .08
    for ax, index in zip(axes[0], steps):
        means, variances, weights = snapshots[index]
        for j, (mu, var, weight) in enumerate(zip(means[state], variances[state], weights[state])):
            color = COLORS[j]
            ax.add_patch(Ellipse(mu[1:3], *list(4 * np.sqrt(var[1:3])),
                                 fill=False, color=color, linewidth=1.6, label=f"Gaussian {j+1}: {weight:.0%}"))
            ax.scatter(*mu[1:3], color=color, marker="x")
        ax.legend(fontsize=8)
        ax.set(xlim=(lo[0] - padding[0], hi[0] + padding[0]),
               ylim=(lo[1] - padding[1], hi[1] + padding[1]),
               xlabel="MFCC[1] chuẩn hóa", title="Khởi tạo" if not index else f"Sau vòng {index}")
        ax.grid(alpha=.2)
    axes[0, 0].set_ylabel("MFCC[2] chuẩn hóa")
    fig.suptitle(f"Từ «{word}» · trạng thái {state + 1} · ellipse bán trục 2 độ lệch chuẩn")
    save(fig, filename)


def feature_space(samples, words, filename):
    # Six labels keep the scatter readable. Use only dimensions of the input vectors.
    selected = list(words)[:6]
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    for word_id, color in zip(selected, COLORS):
        data = np.vstack([s.features.mean(axis=0) for s in samples if s.label == word_id])
        ax.scatter(data[:, 1], data[:, 2], color=color, alpha=.7,
                   label=f"{word_id} · {words[word_id]}")
    ax.set(title="Sáu từ minh họa trên hai chiều MFCC gốc",
           xlabel="MFCC[1] chuẩn hóa", ylabel="MFCC[2] chuẩn hóa")
    ax.legend(ncols=3)
    ax.grid(alpha=.19)
    save(fig, filename)
