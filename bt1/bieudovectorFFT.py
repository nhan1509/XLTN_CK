"""Ve cac ket qua BT1 tu file da xuat boi bt1.py.
Chay tai thu muc goc repository: python bt1/ve_bieu_do.py
"""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Luu PNG khong can cua so do thi
import matplotlib.pyplot as plt
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / 'results'
DATASET = ROOT / 'Dataset_vowels'
LABELS = ['a', 'e', 'i', 'o', 'u']
NFFTS = [512, 1024, 2048]
OUT.mkdir(parents=True, exist_ok=True)


def read_predictions(nfft):
    path = OUT / f'predictions_nfft_{nfft}.csv'
    with path.open('r', encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def load_features(nfft):
    with np.load(OUT / f'features_nfft_{nfft}.npz', allow_pickle=False) as z:
        return {name: z[name].copy() for name in z.files}


# 1. Ve 5 vector FFT tren cung do thi (dung mau train)
def plot_prototypes(nfft=512):
    feat = load_features(nfft)
    prototypes = feat['prototypes']   # (5, NFFT)
    labels = [str(x) for x in feat['labels']]
    assert prototypes.shape == (5, nfft), prototypes.shape

    # FFT tin hieu thuc doi xung, chi ve nua pho duong de de doc
    freq = np.fft.rfftfreq(nfft, d=1 / 16000)[:nfft // 2 + 1]
    plt.figure(figsize=(11, 5))
    for i, label in enumerate(labels):
        plt.plot(freq, prototypes[i, :len(freq)], label=f'/{label}/', linewidth=1.5)
    plt.title(f'5 vector mau nguyen am - NFFT={nfft}')
    plt.xlabel('Tan so (Hz)')
    plt.ylabel('Bien do FFT trung binh')
    plt.legend(ncol=5)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT / f'prototypes_nfft_{nfft}.png', dpi=180)
    plt.close()


# 2. So sanh accuracy tren 3 NFFT va in bang du doan tung file
# predictions CSV cua bt1.py chua true_label/predicted_label.
def plot_accuracy():
    accuracies = []
    for nfft in NFFTS:
        rows = read_predictions(nfft)
        correct = sum(r['true_label'] == r['predicted_label'] for r in rows)
        total = len(rows)
        accuracy = 100 * correct / total
        accuracies.append(accuracy)
        print(f'NFFT={nfft}: {correct}/{total} = {accuracy:.2f}%')

    plt.figure(figsize=(7, 5))
    bars = plt.bar([str(x) for x in NFFTS], accuracies)
    for bar, acc in zip(bars, accuracies):
        plt.text(bar.get_x() + bar.get_width() / 2, acc + 1,
                 f'{acc:.2f}%', ha='center')
    plt.ylim(0, 105)
    plt.xlabel('NFFT')
    plt.ylabel('Do chinh xac (%)')
    plt.title('So sanh accuracy cua ba NFFT')
    plt.tight_layout()
    plt.savefig(OUT / 'accuracy_comparison.png', dpi=180)
    plt.close()
    return NFFTS[int(np.argmax(accuracies))]  # Dong hang: chon NFFT nho nhat


# 3. Confusion matrix cua NFFT co accuracy tot nhat
def plot_confusion(nfft):
    rows = read_predictions(nfft)
    matrix = np.zeros((5, 5), dtype=int)
    for r in rows:
        i = LABELS.index(r['true_label'])
        j = LABELS.index(r['predicted_label'])
        matrix[i, j] += 1

    plt.figure(figsize=(7, 6))
    plt.imshow(matrix, cmap='Blues')
    plt.colorbar(label='So file')
    plt.xticks(range(5), [f'/{x}/' for x in LABELS])
    plt.yticks(range(5), [f'/{x}/' for x in LABELS])
    plt.xlabel('Nhan du doan')
    plt.ylabel('Nhan dung')
    plt.title(f'Confusion matrix - NFFT={nfft}')
    threshold = matrix.max() / 2
    for i in range(5):
        for j in range(5):
            plt.text(j, i, str(matrix[i, j]), ha='center', va='center',
                     color='white' if matrix[i, j] > threshold else 'black',
                     fontweight='bold' if i == j else 'normal')
    plt.tight_layout()
    plt.savefig(OUT / 'confusion_matrix_best.png', dpi=180)
    plt.close()

    hits = np.diag(matrix)
    errors = matrix.sum(axis=1) - hits
    print('Nhan dung nhieu nhat:', LABELS[np.argmax(hits)], hits.max())
    print('Nhan sai nhieu nhat:', LABELS[np.argmax(errors)], errors.max())
    print('Confusion matrix:\n', matrix)


# 4. Ve cac file train tren hai chieu FFT bat ky
def plot_scatter_2d(nfft=1024, bin_x=32, bin_y=96):
    f = load_features(nfft)
    X = f['X_train']
    y = f['y_train'].astype(str)
    prototypes = f['prototypes']
    assert X.shape[1] == nfft
    assert 0 <= bin_x < nfft and 0 <= bin_y < nfft

    plt.figure(figsize=(8, 6))
    for i, label in enumerate(LABELS):
        selected = y == label
        plt.scatter(X[selected, bin_x], X[selected, bin_y],
                    s=36, alpha=0.65, label=f'/{label}/')
        plt.scatter(prototypes[i, bin_x], prototypes[i, bin_y],
                    s=180, marker='*', edgecolors='black', linewidths=0.8)
    hz_x, hz_y = bin_x * 16000 / nfft, bin_y * 16000 / nfft
    plt.xlabel(f'Bien do FFT[{bin_x}] ({hz_x:g} Hz)')
    plt.ylabel(f'Bien do FFT[{bin_y}] ({hz_y:g} Hz)')
    plt.title(f'Phan bo nguyen am tren 2 chieu FFT (NFFT={nfft})')
    plt.legend(ncol=5)
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(OUT / f'scatter_2d_nfft_{nfft}.png', dpi=180)
    plt.close()


# 5. Ve phan doan RMS va vung 1/3 giua (minh hoa mot file train)
def plot_segmentation():
    path = DATASET / 'NguyenAmHuanLuyen-16k' / '01MDA' / 'a.wav'
    fs, wav = wavfile.read(path)
    if wav.ndim != 1 or fs != 16000:
        raise ValueError('Vi du can WAV mono 16kHz')
    x = wav.astype(np.float64)
    if np.issubdtype(wav.dtype, np.integer):
        x /= max(abs(np.iinfo(wav.dtype).min), np.iinfo(wav.dtype).max)
    x -= x.mean()
    frame_len, hop = 400, 160
    starts = np.arange(0, len(x) - frame_len + 1, hop)
    rms = np.array([np.sqrt(np.mean(x[s:s + frame_len] ** 2)) for s in starts])
    threshold = rms.max() * 10 ** (-30 / 20)
    active = np.flatnonzero(rms > threshold)
    if len(active) == 0:
        raise ValueError('Khong phat hien duoc vung am thanh')
    start = int(starts[active[0]])
    end = min(len(x), int(starts[active[-1]]) + frame_len)
    mid_start = start + (end - start) // 3
    mid_end = start + 2 * (end - start) // 3

    time = np.arange(len(x)) / fs
    fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    ax[0].plot(time, x, linewidth=0.7)
    ax[0].set_ylabel('Bien do')
    ax[0].set_title('Phan doan nguyen am: 01MDA/a.wav')
    centers = (starts + frame_len / 2) / fs
    ax[1].plot(centers, rms, label='RMS')
    ax[1].axhline(threshold, color='darkorange', linestyle='--', label='Nguong RMS')
    ax[1].set_ylabel('RMS')
    ax[1].set_xlabel('Thoi gian (giay)')
    ax[1].legend()
    for a in ax:
        a.axvspan(start / fs, end / fs, alpha=0.15, color='blue', label='Vung nguyen am')
        a.axvspan(mid_start / fs, mid_end / fs, alpha=0.3, color='green', label='1/3 giua')
        a.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUT / 'segmentation_example.png', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    for n in NFFTS:
        plot_prototypes(n)
    best = plot_accuracy()
    plot_confusion(best)
    plot_scatter_2d()
    plot_segmentation()
    print('Da luu cac hinh PNG vao:', OUT)
    print('Bang du doan tung file: predictions_nfft_512.csv, ..._1024.csv, ..._2048.csv')
