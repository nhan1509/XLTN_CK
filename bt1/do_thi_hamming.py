"""BT1 - Ve rieng do thi cua so Hamming va tac dong len mot khung WAV.

Dat file nay vao thu muc bt1/ cua du an, sau do chay tai thu muc goc:
    python bt1/do_thi_hamming.py

Can: numpy, scipy, matplotlib, Dataset_vowels.
Anh ket qua: bt1/results/bt1_hamming_window.png
"""

from pathlib import Path
import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")  # Xuat file PNG, khong can mo cua so
import matplotlib.pyplot as plt
from scipy.io import wavfile


ROOT = Path(__file__).resolve().parent.parent
RESULTS = Path(__file__).resolve().parent / "results"
DEFAULT_WAV = ROOT / "Dataset_vowels" / "NguyenAmHuanLuyen-16k" / "01MDA" / "a.wav"
SAMPLE_RATE = 16_000
FRAME_LEN = 400         # 25 ms
HOP_LEN = 160           # 10 ms
TRIM_DB = 30.0


def load_and_choose_frame(wav_path: Path):
    """Chon khung giua cua 1/3 giua nguyen am, khop voi tien xu ly bt1.py."""
    if not wav_path.is_file():
        raise FileNotFoundError(f"Khong tim thay WAV: {wav_path}")

    fs, raw = wavfile.read(wav_path)
    if fs != SAMPLE_RATE or raw.ndim != 1 or raw.dtype != np.int16:
        raise ValueError("WAV phai la mono, 16 kHz, PCM16 (int16)")

    x = raw.astype(np.float64) / 32768.0
    x -= x.mean()  # Loai DC
    if len(x) < FRAME_LEN:
        raise ValueError("WAV ngan hon 25 ms")

    # RMS cho cac khung 25 ms, hop 10 ms.
    starts = np.arange(0, len(x) - FRAME_LEN + 1, HOP_LEN)
    rms = np.array([
        np.sqrt(np.mean(x[s:s + FRAME_LEN] ** 2)) for s in starts
    ])
    if rms.max() <= np.finfo(float).eps:
        raise ValueError("WAV im lang, khong the chon khung minh hoa")
    threshold = rms.max() * 10 ** (-TRIM_DB / 20)
    active = np.flatnonzero(rms >= threshold)
    if active.size == 0:
        raise ValueError("Khong phat hien duoc vung nguyen am")

    speech_start = int(starts[active[0]])
    speech_end = int(starts[active[-1]] + FRAME_LEN)
    speech_length = speech_end - speech_start
    middle_start = speech_start + speech_length // 3
    middle_end = speech_start + 2 * speech_length // 3
    middle = x[middle_start:middle_end]

    frame_starts = np.arange(0, len(middle) - FRAME_LEN + 1, HOP_LEN)
    if frame_starts.size == 0:
        raise ValueError("Vung 1/3 giua khong du mot khung 400 mau")

    index = len(frame_starts) // 2
    start = int(frame_starts[index])
    frame = middle[start:start + FRAME_LEN]
    return frame, fs, index + 1, len(frame_starts)


def plot_hamming(wav_path: Path, save_path: Path):
    frame, fs, frame_no, total_frames = load_and_choose_frame(wav_path)
    window = np.hamming(FRAME_LEN)  # Cua so symmetric, dung nhu bt1.py
    frame_windowed = frame * window
    time_ms = np.arange(FRAME_LEN) / fs * 1000.0

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(11, 7.5), sharex=True,
        gridspec_kw={"height_ratios": [1, 1.5]},
        layout="constrained"
    )

    # (a) Cua so Hamming rieng biet
    ax1.plot(time_ms, window, color="#1660A8", lw=2.4, label="Hamming w[n]")
    ax1.fill_between(time_ms, 0, window, color="#1660A8", alpha=0.10)
    ax1.set(ylabel="He so cua so", title="(a) Ham cua so Hamming (400 mau = 25 ms)")
    ax1.set_ylim(0, 1.08)
    ax1.legend(loc="upper right")
    ax1.grid(alpha=0.22)
    ax1.annotate(
        "Hai dau ~ 0,08", xy=(time_ms[0], window[0]),
        xytext=(2.0, 0.28), arrowprops={"arrowstyle": "->", "color": "#444"},
        fontsize=10
    )

    # (b) Khung tin hieu thuc truoc/sau nhan Hamming
    ax2.plot(time_ms, frame, color="#8A99A6", lw=1.05, label="Khung goc")
    ax2.plot(time_ms, frame_windowed, color="#D45524", lw=1.35,
             label="Khung sau khi nhan Hamming")
    ax2.set(
        xlabel="Thoi gian trong khung (ms)",
        ylabel="Bien do tin hieu (chuan hoa PCM)",
        title="(b) Tac dong cua Hamming len mot khung nguyen am thuc"
    )
    ax2.legend(loc="upper right")
    ax2.grid(alpha=0.22)
    ax2.set_xlim(0, (FRAME_LEN - 1) / fs * 1000)

    fig.suptitle("BT1 | Minh hoa cua so Hamming trong trich xuat FFT", fontsize=15, fontweight="bold")
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"WAV minh hoa: {wav_path}")
    print(f"Khung duoc chon: {frame_no}/{total_frames} (vung 1/3 giua)")
    print(f"Da luu anh: {save_path}")


def main():
    parser = argparse.ArgumentParser(description="Ve do thi Hamming rieng cho BT1")
    parser.add_argument("--wav", type=Path, default=DEFAULT_WAV,
                        help="Duong dan WAV mono 16kHz PCM16")
    parser.add_argument("--output", type=Path,
                        default=RESULTS / "bt1_hamming_window.png")
    args = parser.parse_args()
    plot_hamming(args.wav.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
