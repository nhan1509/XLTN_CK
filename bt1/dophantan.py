
"""
BT1 - Truc quan hoa bo sung cho nhan dang nguyen am FFT.

Tao 3 bieu do:
1. Khoang cach Euclidean cua mot file test den 5 mau.
2. Ma tran khoang cach giua 5 vector mau nguyen am.
3. Boxplot do phan tan cua cac file train.

Chay tu thu muc goc repository:
    python bt1/bieu_do_bo_sung.py

Yeu cau: da chay bt1.py de tao features va predictions.
"""

from pathlib import Path
import csv
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent / "results"
LABELS = ["a", "e", "i", "o", "u"]
NFFTS = [512, 1024, 2048]

OUT.mkdir(parents=True, exist_ok=True)


# ============================================
# DOC DU LIEU DA XUAT TU BT1.PY
# ============================================

def read_predictions(nfft):
    path = OUT / f"predictions_nfft_{nfft}.csv"

    with path.open(
        "r", encoding="utf-8-sig", newline=""
    ) as f:
        return list(csv.DictReader(f))


def load_features(nfft):
    path = OUT / f"features_nfft_{nfft}.npz"

    with np.load(path, allow_pickle=False) as z:
        return {
            name: z[name].copy()
            for name in z.files
        }


def save_figure(filename):
    plt.tight_layout()
    plt.savefig(
        OUT / filename,
        dpi=180,
        bbox_inches="tight"
    )
    plt.close()
    print("Da tao:", filename)


# ============================================
# 1. KHOANG CACH EUCLIDEAN CUA FILE TEST
# ============================================

def plot_test_distances(nfft=512):

    rows = read_predictions(nfft)

    # Uu tien tim file /u/ bi nham thanh /i/.
    # Neu khong co, chon truong hop sai dau tien.
    # Neu khong co truong hop sai, chon file dau tien.

    selected = next(
        (
            r for r in rows
            if r["true_label"] == "u"
            and r["predicted_label"] == "i"
        ),
        None
    )

    if selected is None:
        selected = next(
            (
                r for r in rows
                if r["true_label"] != r["predicted_label"]
            ),
            None
        )

    if selected is None:
        selected = rows[0]

    distances = np.array([
        float(selected[f"distance_{v}"])
        for v in LABELS
    ])

    predicted = selected["predicted_label"]
    actual = selected["true_label"]

    colors = [
        "tomato" if v == predicted else "steelblue"
        for v in LABELS
    ]

    fig, ax = plt.subplots(figsize=(9, 5.5))

    bars = ax.bar(
        [f"/{v}/" for v in LABELS],
        distances,
        color=colors
    )

    for bar, value in zip(bars, distances):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(distances) * 0.02,
            f"{value:.2f}",
            ha="center"
        )

    ax.set_xlabel("Vector mau nguyen am")
    ax.set_ylabel("Khoang cach Euclidean")

    ax.set_title(
        f"BT1 - Khoang cach tu file test den 5 mau\n"
        f"{selected['file']}\n"
        f"NFFT={nfft} | Dung: /{actual}/"
        f" | Du doan: /{predicted}/"
    )

    ax.set_ylim(0, max(distances) * 1.2)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)

    save_figure("bt1_test_distances.png")

    print(
        "File duoc minh hoa:",
        selected["file"]
    )


# ============================================
# 2. MA TRAN KHOANG CACH 5 VECTOR MAU
# ============================================

def plot_prototype_distance_heatmap(nfft=1024):

    features = load_features(nfft)

    prototypes = features["prototypes"]
    labels = features["labels"].astype(str)

    n = len(labels)
    matrix = np.zeros((n, n))

    for i in range(n):
        for j in range(n):
            matrix[i, j] = np.linalg.norm(
                prototypes[i] - prototypes[j]
            )

    fig, ax = plt.subplots(figsize=(8, 6.5))

    im = ax.imshow(matrix, cmap="YlOrRd")

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))

    ax.set_xticklabels(
        [f"/{v}/" for v in labels]
    )
    ax.set_yticklabels(
        [f"/{v}/" for v in labels]
    )

    ax.set_xlabel("Vector mau")
    ax.set_ylabel("Vector mau")

    ax.set_title(
        "BT1 - Khoang cach Euclidean\n"
        f"giua 5 vector mau FFT (NFFT={nfft})"
    )

    threshold = matrix.max() * 0.6

    for i in range(n):
        for j in range(n):
            value = matrix[i, j]

            ax.text(
                j, i,
                f"{value:.2f}",
                ha="center",
                va="center",
                color=(
                    "white"
                    if value > threshold
                    else "black"
                )
            )

    fig.colorbar(
        im, ax=ax,
        label="Khoang cach Euclidean"
    )

    save_figure(
        "bt1_prototype_distance_heatmap.png"
    )

    # Tim cap nguyen am co vector mau gan nhau nhat
    upper = np.triu_indices(n, k=1)
    min_idx = np.argmin(matrix[upper])

    i = upper[0][min_idx]
    j = upper[1][min_idx]

    print(
        "Hai vector mau gan nhau nhat:",
        labels[i], labels[j],
        "| Khoang cach:",
        f"{matrix[i, j]:.4f}"
    )


# ============================================
# 3. BOXPLOT DO PHAN TAN DU LIEU TRAIN
# ============================================

def plot_train_distance_boxplot(nfft=1024):

    features = load_features(nfft)

    X_train = features["X_train"]
    y_train = features["y_train"].astype(str)

    distances_by_vowel = []

    # Dung trung binh leave-one-out:
    # Moi file so voi mau trung binh cua
    # NHUNG file cung lop CON LAI.
    # Tranh viec file tu tham gia tao mau cua chinh no.

    for vowel in LABELS:

        X_class = X_train[y_train == vowel]

        if len(X_class) < 2:
            raise ValueError(
                f"Can it nhat 2 file train cho /{vowel}/"
            )

        total_vector = X_class.sum(axis=0)
        n = len(X_class)

        class_distances = []

        for x in X_class:

            loo_prototype = (
                total_vector - x
            ) / (n - 1)

            distance = np.linalg.norm(
                x - loo_prototype
            )

            class_distances.append(distance)

        distances_by_vowel.append(
            class_distances
        )

    fig, ax = plt.subplots(figsize=(9, 5.5))

    ax.boxplot(
        distances_by_vowel,
        tick_labels=[
            f"/{v}/" for v in LABELS
        ],
        showmeans=True,
        patch_artist=False
    )

    ax.set_xlabel("Nguyen am")
    ax.set_ylabel(
        "Khoang cach Euclidean den mau cung lop"
    )

    ax.set_title(
        "BT1 - Do phan tan FFT giua nguoi noi\n"
        f"NFFT={nfft} | Mau leave-one-out"
    )

    ax.grid(axis="y", alpha=0.25)

    save_figure(
        "bt1_train_distance_boxplot.png"
    )

    for vowel, values in zip(
        LABELS, distances_by_vowel
    ):
        print(
            f"/{vowel}/ - "
            f"Trung binh: {np.mean(values):.4f}, "
            f"Trung vi: {np.median(values):.4f}"
        )


# ============================================
# CHUONG TRINH CHINH
# ============================================

def main():

    print("BAT DAU VE BIEU DO BO SUNG BT1")

    plot_test_distances(nfft=512)

    plot_prototype_distance_heatmap(
        nfft=1024
    )

    plot_train_distance_boxplot(
        nfft=1024
    )

    print()
    print("HOAN THANH!")
    print("Thu muc ket qua:", OUT)


if __name__ == "__main__":
    main()
