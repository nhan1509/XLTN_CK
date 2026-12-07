"""BT1 - Buoc 5: Do thi pho FFT tung khung va pho FFT trung binh mot file WAV.

Chay tai thu muc goc repository (sau khi cai numpy, scipy, matplotlib):
    python bt1/do_thi_fft_trung_binh_buoc5.py

Tuy chon:
    python bt1/do_thi_fft_trung_binh_buoc5.py --nfft 512
    python bt1/do_thi_fft_trung_binh_buoc5.py --wav Dataset_vowels/NguyenAmHuanLuyen-16k/01MDA/e.wav

Ket qua mac dinh: bt1/results/bt1_mean_fft_per_file.png

Quy trinh tinh toan khop voi bt1.py:
PCM16 / 32768, tru DC, RMS tren khung 400 voi buoc 160, nguong -30 dB,
lay 1/3 giua vung phat hien, chia khung 400/160, Hamming,
mean(abs(fft(frame * window, n=NFFT)), axis=frames).
"""

from pathlib import Path
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.io import wavfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEFAULT_WAV = ROOT / "Dataset_vowels" / "NguyenAmHuanLuyen-16k" / "01MDA" / "a.wav"
DEFAULT_OUT = HERE / "results" / "bt1_mean_fft_per_file.png"
FS = 16_000
FRAME_LEN = 400
HOP = 160


def compute_frame_spectra(wav_path: Path, nfft: int):
    fs, raw = wavfile.read(wav_path)
    if fs != FS or raw.ndim != 1 or raw.dtype != np.int16:
        raise ValueError(f"Can file WAV mono 16 kHz PCM16: {wav_path}")
    if len(raw) < FRAME_LEN:
        raise ValueError("File WAV ngan hon 400 mau")

    x = raw.astype(np.float64) / 32768.0
    x -= x.mean()
    all_frames = np.lib.stride_tricks.sliding_window_view(x, FRAME_LEN)[::HOP]
    rms = np.sqrt(np.mean(all_frames ** 2, axis=1))
    peak = float(rms.max())
    if peak <= np.finfo(float).eps:
        raise ValueError("File WAV khong co tin hieu")

    threshold = peak * 10.0 ** (-30 / 20)
    active = np.flatnonzero(rms >= threshold)
    start = int(active[0] * HOP)
    end = int(active[-1] * HOP + FRAME_LEN)

    mid_start = start + (end - start) // 3
    mid_end = start + 2 * (end - start) // 3
    mid_signal = x[mid_start:mid_end]
    if len(mid_signal) < FRAME_LEN:
        raise ValueError("Vung 1/3 giua ngan hon 400 mau")

    frames = np.lib.stride_tricks.sliding_window_view(mid_signal, FRAME_LEN)[::HOP]
    windowed = frames * np.hamming(FRAME_LEN)
    full_spectra = np.abs(np.fft.fft(windowed, n=nfft, axis=1))
    mean_vector = full_spectra.mean(axis=0)
    # Chi ve nua pho duong. Vector nhan dang van chua du NFFT phan tu.
    half = nfft // 2 + 1
    freq = np.arange(half) * fs / nfft
    return freq, full_spectra[:, :half], mean_vector[:half], len(frames), mid_start / fs, mid_end / fs


def plot(wav_path: Path, out: Path, nfft: int):
    freq, spectra, mean_spectrum, n_frames, t0, t1 = compute_frame_spectra(wav_path, nfft)
    fig, axes = plt.subplots(2, 1, figsize=(12.5, 8.2), sharex=True, layout="constrained")

    # (a) Pho tung khung, moi duong ung voi 1 khung.
    ax = axes[0]
    colors = plt.cm.viridis(np.linspace(0.1, 0.85, n_frames))
    for i in range(n_frames):
        ax.plot(freq, spectra[i], lw=1.2, alpha=0.78, color=colors[i])
    ax.set_title("(a) Phổ biên độ FFT của từng khung 25 ms", fontsize=13, weight="bold", loc="left")
    ax.set_ylabel("Biên độ |FFT|")
    ax.grid(alpha=0.22)
    ax.text(0.985, 0.93, f"{n_frames} khung   •   Hamming   •   NFFT = {nfft}",
            ha="right", va="top", transform=ax.transAxes, fontsize=10,
            bbox={"facecolor":"white","edgecolor":"#dddddd","boxstyle":"round,pad=0.5","alpha":0.95})

    # (b) Trung binh theo tung toa do k; duong dam la vector dac trung file.
    ax = axes[1]
    for i in range(n_frames):
        ax.plot(freq, spectra[i], lw=0.9, color="#94a3b8", alpha=0.33)
    ax.plot(freq, mean_spectrum, lw=2.6, color="#d9480f", zorder=5)
    ax.legend(handles=[
        Line2D([0], [0], color="#94a3b8", lw=1.2, label="Phổ từng khung"),
        Line2D([0], [0], color="#d9480f", lw=2.6, label="Phổ FFT trung bình của file"),
    ], loc="upper right", frameon=True)
    ax.set_title("(b) Lấy trung bình phổ từng khung → một vector đặc trưng cho file", fontsize=13, weight="bold", loc="left")
    ax.set_ylabel("Biên độ |FFT|")
    ax.set_xlabel("Tần số (Hz) — hiển thị nửa phổ dương 0–8000 Hz")
    ax.set_xlim(0, FS / 2)
    ax.grid(alpha=0.22)
    ax.text(0.025, 0.92, r"$F_{file}[k] = \frac{1}{M}\sum_{t=1}^{M}|FFT_t[k]|$",
            transform=ax.transAxes, ha="left", va="top", fontsize=13,
            bbox={"facecolor":"white","edgecolor":"#dddddd","boxstyle":"round,pad=0.4","alpha":0.95})

    fig.suptitle("BT1 • BƯỚC 5: XÂY DỰNG VECTOR FFT TRUNG BÌNH CHO MỘT FILE WAV\n"
                 f"Dữ liệu thật: {wav_path.parent.name}/{wav_path.name}  |  vùng 1/3 giữa: {t0:.3f}–{t1:.3f} s  |  vector {nfft} chiều",
                 fontsize=15, weight="bold")
    fig.savefig(out, dpi=190, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return n_frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wav", type=Path, default=DEFAULT_WAV,
                        help="Duong dan file WAV minh hoa (mac dinh: 01MDA/a.wav)")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT,
                        help="Duong dan PNG dau ra")
    parser.add_argument("--nfft", type=int, choices=(512, 1024, 2048), default=1024)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    n = plot(args.wav.resolve(), args.output.resolve(), args.nfft)
    print(f"Da luu anh: {args.output.resolve()}")
    print(f"So khung FFT: {n}; chieu dai vector: {args.nfft}")


if __name__ == "__main__":
    main()
