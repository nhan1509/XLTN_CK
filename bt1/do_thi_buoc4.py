"""
BT1 - Minh hoa Buoc 4:
1) Chia khung tin hieu
2) Ap dung cua so Hamming
3) Tinh FFT voi NFFT = 512, 1024, 2048

Chay tai thu muc goc du an:
    python bt1/do_thi_buoc4.py

Ket qua:
    bt1/results/bt1_framing_hamming_fft.png
"""

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.io import wavfile

# =========================
# Cau hinh
# =========================
ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "Dataset_vowels"
OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(parents=True, exist_ok=True)

FRAME_LEN = 400          # 25 ms tai 16 kHz
HOP = 160                # 10 ms
FS_EXPECTED = 16000
NFFTS = [512, 1024, 2048]

# File minh hoa
EXAMPLE_WAV = DATASET / "NguyenAmHuanLuyen-16k" / "01MDA" / "a.wav"


# =========================
# Ham ho tro
# =========================
def load_wav_normalized(path):
    fs, wav = wavfile.read(path)

    if wav.ndim != 1:
        raise ValueError("Can file WAV mono")

    x = wav.astype(np.float64)

    if np.issubdtype(wav.dtype, np.integer):
        max_abs = max(abs(np.iinfo(wav.dtype).min), np.iinfo(wav.dtype).max)
        x /= max_abs

    x -= x.mean()

    return fs, x


def detect_vowel_region(x, frame_len=FRAME_LEN, hop=HOP, threshold_db=-30):
    """
    Tim vung am thanh dua tren RMS.
    """
    starts = np.arange(0, len(x) - frame_len + 1, hop)
    if len(starts) == 0:
        raise ValueError("Tin hieu qua ngan de chia khung")

    rms = np.array([
        np.sqrt(np.mean(x[s:s + frame_len] ** 2))
        for s in starts
    ])

    threshold = rms.max() * 10 ** (threshold_db / 20.0)
    active = np.flatnonzero(rms > threshold)

    if len(active) == 0:
        raise ValueError("Khong phat hien duoc vung nguyen am")

    start = int(starts[active[0]])
    end = min(len(x), int(starts[active[-1]]) + frame_len)

    return start, end, starts, rms, threshold


def middle_third(start, end):
    mid_start = start + (end - start) // 3
    mid_end = start + 2 * (end - start) // 3
    return mid_start, mid_end


def frame_signal(x, frame_len=FRAME_LEN, hop=HOP):
    """
    Tra ve:
    - frames: ma tran (so_khung, frame_len)
    - starts: vi tri bat dau tung khung trong x
    """
    starts = np.arange(0, len(x) - frame_len + 1, hop)
    frames = np.array([x[s:s + frame_len] for s in starts])
    return frames, starts


def magnitude_spectrum(frame, fs, nfft):
    window = np.hamming(len(frame))
    xw = frame * window
    spec = np.abs(np.fft.rfft(xw, n=nfft))
    freq = np.fft.rfftfreq(nfft, d=1 / fs)
    return freq, spec, xw, window


# =========================
# Ve do thi
# =========================
def plot_step4_demo():
    if not EXAMPLE_WAV.exists():
        raise FileNotFoundError(
            f"Khong tim thay file minh hoa: {EXAMPLE_WAV}"
        )

    fs, x = load_wav_normalized(EXAMPLE_WAV)

    if fs != FS_EXPECTED:
        raise ValueError(
            f"Can file 16 kHz, nhung nhan duoc {fs} Hz"
        )

    # Tim vung nguyen am va lay 1/3 giua
    start, end, _, _, _ = detect_vowel_region(x)
    mid_start, mid_end = middle_third(start, end)
    stable = x[mid_start:mid_end]

    # Chia khung tren vung 1/3 giua
    frames, frame_starts_local = frame_signal(stable)

    if len(frames) == 0:
        raise ValueError("Vung 1/3 giua qua ngan, khong du tao khung")

    # Chon khung giua de minh hoa
    selected_idx = len(frames) // 2
    frame = frames[selected_idx]
    frame_start_global = mid_start + frame_starts_local[selected_idx]

    # Hamming + FFT
    freq_512, spec_512, frame_hamming, hamming_win = magnitude_spectrum(frame, fs, 512)
    freq_1024, spec_1024, _, _ = magnitude_spectrum(frame, fs, 1024)
    freq_2048, spec_2048, _, _ = magnitude_spectrum(frame, fs, 2048)

    # Truc thoi gian
    time_full = np.arange(len(x)) / fs
    time_stable = np.arange(mid_start, mid_end) / fs
    time_frame = np.arange(FRAME_LEN) / fs * 1000.0  # ms
    starts_global = mid_start + frame_starts_local

    # Tao figure 3 hang
    fig, axes = plt.subplots(3, 1, figsize=(12, 12))

    # ===================================
    # (1) Chia khung tren vung 1/3 giua
    # ===================================
    ax = axes[0]
    ax.plot(time_stable, stable, linewidth=0.8)
    ax.set_title(
        "Buoc 4(a) - Chia khung tren vung 1/3 giua cua nguyen am\n"
        "Khung: 25 ms (400 mau), Buoc dich: 10 ms (160 mau)"
    )
    ax.set_xlabel("Thoi gian (giay)")
    ax.set_ylabel("Bien do")
    ax.grid(alpha=0.25)

    # Danh dau mot so khung dau
    num_show = min(4, len(frame_starts_local))
    for i in range(num_show):
        s = (mid_start + frame_starts_local[i]) / fs
        e = (mid_start + frame_starts_local[i] + FRAME_LEN) / fs
        ax.axvspan(s, e, alpha=0.18, label=f"Khung {i+1}" if i == 0 else None)

    # Danh dau khung duoc chon
    s_sel = frame_start_global / fs
    e_sel = (frame_start_global + FRAME_LEN) / fs
    ax.axvspan(
        s_sel, e_sel,
        color="orange",
        alpha=0.35,
        label="Khung duoc chon de minh hoa"
    )

    ax.legend(loc="upper right")

    # ===================================
    # (2) Khung goc va sau Hamming
    # ===================================
    ax = axes[1]
    ax.plot(time_frame, frame, label="Khung goc", linewidth=1.2)
    ax.plot(time_frame, frame_hamming, label="Sau khi nhan Hamming", linewidth=1.2)
    ax.set_title(
        "Buoc 4(b) - So sanh khung goc va khung sau khi ap dung cua so Hamming"
    )
    ax.set_xlabel("Thoi gian trong khung (ms)")
    ax.set_ylabel("Bien do")
    ax.grid(alpha=0.25)
    ax.legend()

    # ===================================
    # (3) Pho FFT voi 3 NFFT
    # ===================================
    ax = axes[2]
    ax.plot(freq_512, spec_512, label="NFFT = 512", linewidth=1.2)
    ax.plot(freq_1024, spec_1024, label="NFFT = 1024", linewidth=1.2)
    ax.plot(freq_2048, spec_2048, label="NFFT = 2048", linewidth=1.2)

    ax.set_title(
        "Buoc 4(c) - Pho bien do FFT cua cung mot khung voi 3 gia tri NFFT"
    )
    ax.set_xlabel("Tan so (Hz)")
    ax.set_ylabel("Bien do |FFT|")
    ax.set_xlim(0, fs / 2)
    ax.grid(alpha=0.25)
    ax.legend()

    fig.suptitle(
        "BT1 - Minh hoa quy trinh Chia khung -> Hamming -> FFT",
        fontsize=14,
        y=0.995
    )

    fig.tight_layout(rect=[0, 0, 1, 0.98])

    out_path = OUT / "bt1_framing_hamming_fft.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)

    print("Da tao:", out_path)
    print("File minh hoa:", EXAMPLE_WAV)


if __name__ == "__main__":
    plot_step4_demo()