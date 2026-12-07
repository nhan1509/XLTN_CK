"""Ve bieu do dung/sai va ty le nhan dang cua tung nguyen am BT1.

Dat file nay trong thu muc bt1, cung cap voi bt1.py:
    python .\bt1\bieu_do_theo_nguyen_am.py

Can chay bt1.py truoc de co cac file bt1/results/predictions_nfft_*.csv.
Co the chon cau hinh cu the:
    python .\bt1\bieu_do_theo_nguyen_am.py --nfft 1024
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Xuat PNG, khong can cua so do thi.
import matplotlib.pyplot as plt

LABELS = ("a", "e", "i", "o", "u")
NFFTS = (512, 1024, 2048)
RESULTS_DIR = Path(__file__).resolve().parent / "results"


def read_predictions(nfft: int) -> list[dict[str, str]]:
    csv_path = RESULTS_DIR / f"predictions_nfft_{nfft}.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"Khong tim thay {csv_path}. "
            "Hay chay bt1.py truoc de tao du lieu du doan."
        )
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required = {"true_label", "predicted_label"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"File {csv_path.name} thieu cot {sorted(required)}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"File {csv_path.name} khong co du lieu.")
    for row in rows:
        if row["true_label"] not in LABELS or row["predicted_label"] not in LABELS:
            raise ValueError(f"Nhan nguyen am khong hop le trong {csv_path.name}: {row}")
    return rows


def choose_nfft(requested: str) -> tuple[int, list[dict[str, str]]]:
    if requested != "auto":
        nfft = int(requested)
        return nfft, read_predictions(nfft)

    # Chon cau hinh co accuracy cao nhat; neu hoa, uu tien NFFT nho hon.
    # Chi xet cac file CSV ton tai de khong bat buoc tai tao 3 bo du lieu.
    available = [n for n in NFFTS if (RESULTS_DIR / f"predictions_nfft_{n}.csv").is_file()]
    if not available:
        raise FileNotFoundError(
            f"Khong tim thay predictions_nfft_*.csv trong {RESULTS_DIR}. "
            "Hay chay bt1.py truoc."
        )
    candidates = []
    for nfft in available:
        rows = read_predictions(nfft)
        correct = sum(row["true_label"] == row["predicted_label"] for row in rows)
        candidates.append((correct / len(rows), -nfft, nfft, rows))
    _, _, best_nfft, best_rows = max(candidates, key=lambda x: (x[0], x[1]))
    return best_nfft, best_rows


def plot_accuracy_per_vowel(nfft: int, rows: list[dict[str, str]]) -> Path:
    correct_counts = []
    wrong_counts = []
    accuracy_percent = []

    for vowel in LABELS:
        vowel_rows = [row for row in rows if row["true_label"] == vowel]
        if not vowel_rows:
            raise ValueError(f"Khong co file test mang nhan /{vowel}/.")
        correct = sum(row["predicted_label"] == vowel for row in vowel_rows)
        wrong = len(vowel_rows) - correct
        correct_counts.append(correct)
        wrong_counts.append(wrong)
        accuracy_percent.append(100.0 * correct / len(vowel_rows))

    x = list(range(len(LABELS)))
    totals = [c + w for c, w in zip(correct_counts, wrong_counts)]
    fig, ax = plt.subplots(figsize=(9, 5.8))
    ax.bar(x, correct_counts, color="#238b63", width=0.65, label="Du doan dung")
    ax.bar(x, wrong_counts, bottom=correct_counts, color="#e46b65", width=0.65, label="Du doan sai")

    for i, (correct, wrong, total, accuracy) in enumerate(
        zip(correct_counts, wrong_counts, totals, accuracy_percent)
    ):
        if correct:
            ax.text(i, correct / 2, str(correct), ha="center", va="center", color="white", fontweight="bold")
        if wrong:
            ax.text(i, correct + wrong / 2, str(wrong), ha="center", va="center", color="white", fontweight="bold")
        ax.text(i, total + 0.35, f"{accuracy:.2f}%", ha="center", va="bottom", fontweight="bold")

    ax.set_xticks(x, [f"/{v}/" for v in LABELS])
    ax.set_ylabel("So file kiem thu")
    ax.set_xlabel("Nguyen am")
    ax.set_title(f"BT1 - Ket qua nhan dang theo tung nguyen am (NFFT={nfft})")
    ax.set_ylim(0, max(totals) + 3)
    ax.set_yticks(range(0, max(totals) + 1, 2))
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    fig.tight_layout()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output_path = RESULTS_DIR / "accuracy_per_vowel.png"
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    print(f"NFFT duoc chon: {nfft}")
    print(f"Tong: {sum(correct_counts)}/{sum(totals)} file dung")
    print("Nguyen am | Dung | Sai | Ty le dung")
    for vowel, correct, wrong, accuracy in zip(LABELS, correct_counts, wrong_counts, accuracy_percent):
        print(f"    /{vowel}/   |  {correct:2d}  | {wrong:2d}  | {accuracy:6.2f}%")
    print(f"Da luu bieu do: {output_path}")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Ve bieu do dung/sai theo tung nguyen am cua BT1.")
    parser.add_argument(
        "--nfft", choices=("auto", "512", "1024", "2048"), default="auto",
        help="NFFT can ve (mac dinh: auto, chon accuracy cao nhat; hoa chon NFFT nho nhat)",
    )
    args = parser.parse_args()
    try:
        nfft, rows = choose_nfft(args.nfft)
        plot_accuracy_per_vowel(nfft, rows)
    except (FileNotFoundError, ValueError) as error:
        parser.exit(1, f"Loi: {error}\n")


if __name__ == "__main__":
    main()
