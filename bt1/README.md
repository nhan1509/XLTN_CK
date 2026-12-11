# Bài 1: Nhận dạng nguyên âm không phụ thuộc người nói dùng đặc trưng phổ FFT

## Thông tin học phần, đề tài và nhóm

| Mục | Thông tin |
|---|---|
| **Tên học phần** | **Xử lý tiếng nói** |
| **Lớp học phần (lớp HP)** | **[CẦN ĐIỀN MÃ LỚP HP]** |
| **Tên đề tài** | **Bài 1: Nhận dạng nguyên âm không phụ thuộc người nói dùng đặc trưng phổ FFT** |
| **Nhóm thực hiện** | **Nhóm 10** (theo slide báo cáo; kiểm tra lại trước khi nộp) |
| **Repository** | <https://github.com/nhan1509/XLTN_CK> |
| **Bài báo tham khảo theo đề** | Ninh Khánh Duy, Nguyễn Bình Thiên, *So sánh hai phương pháp dùng đường bao phổ và ảnh phổ trong tìm kiếm âm thanh*, CITA 2021. BT1 tham khảo cách trích đặc trưng và so khớp mẫu. |

### Danh sách thành viên và GitHub ID

| STT | Họ và tên | MSSV | GitHub ID | Phần việc / đóng góp |
|---:|---|---|---|---|
| 1 | **Nguyễn Văn Hợp** | **[CẦN ĐIỀN]** | **[CẦN ĐIỀN GITHUB ID]** | Cài đặt và chạy thử BT1; phân tích kết quả, biểu đồ và báo cáo (cập nhật theo lịch sử commit thực tế). |

> **Cần bổ sung trước khi nộp:** mã lớp học phần, MSSV và **GitHub username thực tế của Nguyễn Văn Hợp**. Tên chủ repository (`nhan1509`) **không tự động được xem là GitHub ID của thành viên**. Nếu có thành viên khác, bổ sung từng người và GitHub ID riêng để giảng viên theo dõi commit/PR.

### Hai phần chương trình trong repository

- **FFT gốc (bắt buộc):** [bt1.py](bt1.py). Phân đoạn RMS, lấy 1/3 giữa, FFT và so khớp Euclidean; báo cáo Accuracy **44/70 = 62,86%** trên Test.
- **Thí nghiệm mở rộng theo slide:** [BT1_Theo_Slide_Du_3_NFFT.py](BT1_Theo_Slide_Du_3_NFFT.py). Phân đoạn Log-STE, thử Pre-emphasis và chuẩn hóa L2, chọn cấu hình bằng Train-CV và xuất riêng kết quả cho **NFFT 512 / 1024 / 2048**.
- **Nguyên tắc:** mô hình chỉ được học/chọn bằng Train; Test dùng mẫu đã lưu để dự đoán. Hai nhóm kết quả được tách riêng để tránh nhầm FFT gốc với FFT có cải tiến.

> **Vị trí README:** File này được thiết kế để đặt tại **`bt1/README.md`**. Vì vậy, liên kết tương đối như `results/accuracy.csv`, `bt1.py` và `BT1_Theo_Slide_Du_3_NFFT.py` được tính từ thư mục `bt1/`. Các lệnh PowerShell bên dưới phải chạy từ **thư mục gốc repository**.

---

## 1. Phạm vi bài và dữ liệu sử dụng

Chương trình [bt1.py](bt1.py) thực hiện ba công đoạn.

1. Tìm vùng nguyên âm trong WAV và lấy một phần ba ở giữa vùng này.
2. Trích vector phổ FFT: trung bình các khung trong từng file, sau đó trung bình các file của cùng nguyên âm trong tập huấn luyện.
3. So vector của file kiểm thử với năm vector mẫu bằng khoảng cách Euclidean; chọn nhãn có khoảng cách nhỏ nhất.

Ba giá trị cần khảo sát là `N_FFT = 512, 1024, 2048`. Nhãn là `a`, `e`, `i`, `o`, `u`.

### Dữ liệu sử dụng

Chương trình dùng cách chia train/test có sẵn trong `Dataset_vowels/`.

| Tập | Thư mục | Số người | Số WAV | Số WAV mỗi nguyên âm |
|---|---|---:|---:|---:|
| Train | `NguyenAmHuanLuyen-16k` | 28 | 140 | 28 |
| Test | `NguyenAmKiemThu-16k` | 14 | 70 | 14 |

Mỗi thư mục người nói chứa đúng năm WAV mono 16 kHz PCM16 mang tên `a.wav`, `e.wav`, `i.wav`, `o.wav` và `u.wav`. Chương trình báo lỗi nếu hai tập trùng mã người nói hoặc có WAV trùng nội dung theo SHA-256.

Đề mô tả 21 người và 105 WAV mỗi tập. Chương trình lấy số lượng thực tế từ thư mục, dùng **140 WAV train để tạo mẫu** và **70 WAV test để dự đoán và đánh giá**.

## 2. Cách chạy

Dùng PowerShell tại thư mục `XLTN_CK-main` chứa cả `bt1/` và `Dataset_vowels/`. Kết quả đi kèm đã được kiểm chứng với **Python 3.14.10**.

Nếu đã có môi trường `.venv` và đã cài thư viện, chạy lệnh sau.

```powershell
.\.venv\Scripts\python.exe .\bt1\bt1.py --dataset .\Dataset_vowels --output .\bt1\results
```

Nếu cần thiết lập môi trường, chạy hai lệnh dưới đây trước.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\bt1\requirements.txt
```

Tham số `--dataset` mặc định trỏ đến `Dataset_vowels/` cùng cấp với `bt1/`. Tham số `--output` mặc định trỏ đến `bt1/results/`. Mỗi lần chạy tạo hoặc cập nhật các tệp đầu ra của `bt1.py` trong thư mục đã chọn.

| Ví dụ đường dẫn | Vai trò |
|---|---|
| `Dataset_vowels/NguyenAmHuanLuyen-16k/01MDA/a.wav` | Một file /a/ của một người train |
| `Dataset_vowels/NguyenAmKiemThu-16k/32MTP/a.wav` | Một file /a/ của một người test |
| `bt1/bt1.py` | Tiền xử lý, trích FFT, xây năm mẫu, đánh giá và vẽ hình |
| `bt1/requirements.txt` | Thư viện Python cần cài |
| `bt1/results/` | Thư mục đầu ra mặc định của `bt1.py` |

Chương trình dừng và báo tệp cần kiểm tra nếu WAV sai định dạng, im lặng hoặc đoạn giữa vùng nguyên âm ngắn hơn một khung 400 mẫu.

## 3. Tham số trong mã nguồn

Ba cấu hình `N_FFT` dùng chung các tham số phân đoạn và chia khung.

| Thành phần | Cấu hình |
|---|---|
| Sample rate | 16.000 Hz |
| Đọc WAV | Chia mẫu PCM16 cho 32768 rồi trừ trung bình của toàn WAV để loại thành phần DC |
| Khung RMS/FFT | 25 ms = 400 mẫu |
| Bước khung | 10 ms = 160 mẫu |
| Ngưỡng phân đoạn | RMS lớn nhất nhân `10**(-30/20)` |
| Biên nguyên âm | Từ đầu khung đầu tiên đến hết khung cuối cùng có RMS ≥ ngưỡng |
| Vùng ổn định | Một phần ba giữa của vùng nguyên âm đã phát hiện |
| Cửa sổ FFT | Hamming, dài 400 mẫu |
| FFT | Toàn bộ 512, 1024 hoặc 2048 phần tử |
| Đặc trưng | Biên độ `abs(FFT)` trên từng khung, sau đó lấy trung bình cộng |
| Tổng hợp trong file | Trung bình cộng các vector của khung đầy đủ nằm trong vùng ổn định |
| Tổng hợp trong lớp | Trung bình cộng vector file của từng người, trọng số bằng nhau |
| Phân loại | Nhãn có khoảng cách Euclidean nhỏ nhất tới năm vector mẫu |

Phân đoạn giả định mỗi WAV chứa một nguyên âm. Chương trình tính ngưỡng RMS riêng cho từng WAV.

## 4. Làm từng bước và kiểm tra kết quả trung gian

### Bước 1: Kiểm tra dữ liệu và nhãn

`discover_files` xác định tập train và test từ tên thư mục. `load_recording` lấy mã người từ tên thư mục người nói và nhãn chuẩn từ tên WAV. Nhãn chuẩn dùng để gom mẫu train và chấm kết quả test.

### Bước 2: Phân đoạn nguyên âm và lấy một phần ba giữa

Tính RMS cho từng khung:

`rms[m] = sqrt(mean(frame[m] ** 2))`

`load_recording` dùng các khung có `rms >= threshold` để lấy biên `[s, e)`. Với độ dài `L = e - s`, đoạn giữa được cắt như sau.

```python
stable_start = s + L // 3
stable_end = s + 2 * L // 3
stable = audio[stable_start:stable_end]
```

Các chỉ số cắt nằm trong vùng nguyên âm đã phát hiện. Hình phân đoạn thể hiện cả hai vùng trên cùng tín hiệu.

### Bước 3: Chia vùng ổn định thành khung và tính FFT

Giữ cố định khung 400 mẫu và bước 160 mẫu ở cả ba lần khảo sát. Nếu vùng ổn định có `L_stable` mẫu thì số khung đầy đủ là:

`M = 1 + (L_stable - 400) // 160`

`frame_signal` lấy các khung đầy đủ bằng `sliding_window_view` với bước 160 mẫu. `mean_fft_vector` tính vector trung bình như sau.

```python
frames = frame_signal(stable)
windowed = frames * np.hamming(400)
frame_spectra = np.abs(np.fft.fft(windowed, n=n_fft, axis=1))
file_vector = frame_spectra.mean(axis=0)
```

`frame_spectra` có kích thước `M × N_FFT`, còn `file_vector` có kích thước `N_FFT`. Hàm `np.fft.fft` tự bổ sung số 0 từ 400 mẫu đến số điểm FFT yêu cầu.

Với `fs=16000`, bước lưới FFT `fs/N_FFT` lần lượt là 31,25 Hz, 15,625 Hz và 7,8125 Hz. Tăng `N_FFT` lấy mẫu phổ dày hơn trên cùng khung 25 ms.

Các vector được lưu và so khớp theo thứ tự gốc của `np.fft.fft`. Khi vẽ đồ thị, `plot_prototypes` dùng `fftshift` để hiển thị đủ điểm FFT theo thứ tự từ tần số âm đến tần số dương, với 0 Hz ở giữa.

### Bước 4: Xây năm vector mẫu từ tập train

Trong `make_templates`, mỗi nguyên âm `c` lấy trung bình các vector file mang nhãn đó. Mỗi người đóng góp một vector.

```python
prototype_c = train_vectors[train_labels == c].mean(axis=0)
```

Với dataset này, có 28 vector người để tạo mẫu cho mỗi nguyên âm. Kết quả cuối cùng là ma trận năm mẫu, kích thước `5 × N_FFT`, theo thứ tự `a, e, i, o, u`.

### Bước 5: Dự đoán từng file test

File test trải qua cùng quy trình để có vector `v`. Hàm `predict_vectors` tính khoảng cách Euclidean đến năm mẫu và chọn nhãn tương ứng với khoảng cách nhỏ nhất. Với một vector, phép tính tương đương như sau.

```python
distances = np.linalg.norm(prototypes - v[None, :], axis=1)
prediction = LABELS[np.argmin(distances)]
```

Khi các khoảng cách nhỏ nhất bằng nhau, `np.argmin` chọn nhãn xuất hiện trước theo thứ tự `a, e, i, o, u`. Sau khi dự đoán, chương trình đối chiếu với nhãn đúng lấy từ tên WAV và ghi trạng thái Đúng/Sai.

### Bước 6: Lặp ba NFFT và tính accuracy

`accuracy = số file dự đoán đúng / số file test thực tế × 100%`

Đơn vị chấm điểm là **file WAV**. Với dataset này, mẫu số là 70, gồm 14 file cho mỗi nguyên âm. Chương trình lấy mẫu số từ số file test thực tế đã đọc.

## 5. Cách đọc hình đầu ra

| Hình | Dữ liệu thể hiện | Cách đọc |
|---|---|---|
| Waveform và RMS | Một WAV train, vùng nguyên âm, đoạn giữa, ngưỡng | Chương trình lấy đúng phần phát âm để trích đặc trưng thế nào |
| Năm đường phổ mẫu | Năm vector đại diện cùng một đồ thị | Trục ngang là tần số tính bằng Hz. Trục dọc là biên độ phổ FFT trung bình. |
| Scatter hai chiều FFT | Mỗi file train một điểm, màu theo nhãn, dấu sao là mẫu lớp | Độ phân tán theo người và sự chồng lấn giữa các lớp |
| Bảng/cột accuracy | Ba giá trị NFFT | Kết quả thực nghiệm khi chỉ thay số điểm FFT |
| Confusion matrix | Nhãn đúng theo hàng, nhãn dự đoán theo cột | Nguyên âm đúng nhiều nhất, nguyên âm sai nhiều nhất, cặp nhầm nhiều nhất |

### Scatter hai tọa độ FFT

`plot_scatter` minh họa dữ liệu train với `N_FFT = 1024`. Hai trục là biên độ của phần tử `32` và `96`, tương ứng 500 Hz và 1500 Hz. Hình có 140 điểm dữ liệu, gồm 28 điểm mỗi nguyên âm. Năm dấu sao biểu diễn năm vector mẫu tại hai tọa độ đó.

### Cách đọc confusion matrix

Hàng biểu diễn nhãn đúng và cột biểu diễn nhãn dự đoán. Đường chéo đếm số file dự đoán đúng. Mỗi hàng có 14 file và tổng toàn ma trận là 70 file.

Viền xanh đánh dấu ô đường chéo có số file đúng lớn nhất. Nhãn tím đánh dấu hàng có tổng số dự đoán sai lớn nhất. Viền cam đánh dấu ô ngoài đường chéo có số lần nhầm nhiều nhất. Hình đánh dấu mọi trường hợp đồng hạng.

## 6. Kết quả trên dataset và các file đầu ra

<!-- RESULTS_TABLE:START -->
Kết quả dưới đây dùng **140 WAV train của 28 người và 70 WAV test của 14 người**. [Tải bảng độ chính xác CSV](results/accuracy.csv).

| NFFT | Số chiều | Số file đúng / tổng test | Accuracy |
|---:|---:|---:|---:|
| 512 | 512 | 44/70 | 62.86% |
| 1024 | 1024 | 44/70 | 62.86% |
| 2048 | 2048 | 44/70 | 62.86% |

Ba cấu hình có cùng số file đúng và cùng ma trận nhầm lẫn. Chương trình chọn `N_FFT = 512` cho ma trận tổng hợp vì ưu tiên số điểm FFT nhỏ hơn khi đồng hạng. [Tải ma trận nhầm lẫn CSV](results/confusion_matrix_best.csv).

| Nhãn đúng / dự đoán | /a/ | /e/ | /i/ | /o/ | /u/ | Tổng |
|---|---:|---:|---:|---:|---:|---:|
| /a/ | 7 | 0 | 4 | 3 | 0 | 14 |
| /e/ | 0 | 8 | 4 | 2 | 0 | 14 |
| /i/ | 0 | 0 | 12 | 0 | 2 | 14 |
| /o/ | 1 | 2 | 2 | 9 | 0 | 14 |
| /u/ | 0 | 0 | 6 | 0 | 8 | 14 |

- **/i/** được nhận dạng đúng nhiều nhất, với **12/14 file**.
- **/a/** có tổng số file bị nhận dạng sai nhiều nhất, với **7/14 file**.
- Cặp nhầm nhiều nhất là **/u/ → /i/**, với **6 file**.
- Tổng đường chéo là **44** và tổng toàn ma trận là **70**.

![Phân đoạn và một phần ba giữa](results/segmentation_example.png)

![Năm vector mẫu nguyên âm với NFFT 512](results/prototypes_nfft_512.png)

![Hai chiều FFT: toàn bộ dữ liệu và phần phóng to](results/scatter_2d_nfft_1024.png)

Hình scatter hiển thị toàn bộ dữ liệu bên trái và phóng to vùng có nhiều điểm bên phải.

![Ma trận nhầm lẫn BT1](results/confusion_matrix_best.png)
<!-- RESULTS_TABLE:END -->

### Các tệp do `bt1.py` tạo

<!-- OUTPUT_TABLE:START -->
| Tệp trong `bt1/results/` | Nội dung |
|---|---|
| `accuracy.csv` | Ba NFFT, số chiều, số người, số file đúng/tổng và accuracy |
| `predictions_nfft_512.csv`, `predictions_nfft_1024.csv`, `predictions_nfft_2048.csv` | Nhãn thật, nhãn dự đoán và năm khoảng cách cho từng WAV. Cột `status` ghi `Đúng` hoặc `Sai`, tương ứng với `1` hoặc `0` trong cột `correct`. |
| `features_nfft_512.npz`, `features_nfft_1024.npz`, `features_nfft_2048.npz` | Vector train/test, nhãn, mã người, đường dẫn, năm mẫu và khoảng cách dự đoán |
| `manifest.csv` | Danh sách WAV, thời lượng, biên nguyên âm/đoạn giữa, số khung và SHA-256 |
| `summary.json` | Cấu hình, môi trường chạy, bộ chia, độ chính xác và các lớp/cặp nhầm nổi bật |
| `segmentation_example.png` | Waveform + RMS, vùng nguyên âm và một phần ba giữa |
| `prototypes_nfft_512.png`, `prototypes_nfft_1024.png`, `prototypes_nfft_2048.png` | Năm mẫu nguyên âm trên một đồ thị cho mỗi NFFT |
| `scatter_2d_nfft_1024.png` | Hai tọa độ FFT 500/1500 Hz của các file train, toàn cảnh và phần phóng to |
| `accuracy_comparison.png` | Biểu đồ so sánh ba NFFT |
| `confusion_matrix_best.csv`, `confusion_matrix_best.png` | Ma trận được chọn để báo cáo; hình đánh dấu lớp đúng nhất, lớp sai nhất và cặp nhầm nhất |
| `confusion_matrix_nfft_512.csv`, `confusion_matrix_nfft_1024.csv`, `confusion_matrix_nfft_2048.csv` | Ma trận của từng cấu hình để đối chiếu |

Ví dụ đọc lại vector bằng NumPy từ thư mục gốc dự án.

```python
import numpy as np
z = np.load('bt1/results/features_nfft_1024.npz', allow_pickle=False)
print(z['X_train'].shape)   # (140, 1024) trên Dataset_vowels
print(z['X_test'].shape)    # (70, 1024)
print(z['prototypes'].shape)  # (5, 1024)
```
<!-- OUTPUT_TABLE:END -->

## 7. Tài liệu đối chiếu

- Đề *K23KTMT - Yêu cầu bài thi CK - Phân tích phổ và nhận dạng tiếng nói*, phần BT1.
- *Chapter6 - SPEECH SIGNAL PROCESSING*, phần phân đoạn tín hiệu tiếng nói và khoảng lặng.
- Trang 4–5 minh họa cửa sổ Hamming và phép tính `abs(fft(...))`. [Hands-on lab on Speech Processing – Frequency-domain processing (2021)](https://www.csd.uoc.gr/~hy578/2021/Project0_Part2.pdf).
- Ninh Khánh Duy, Nguyễn Bình Thiên, CITA 2021, trang 153–163. [So sánh hai phương pháp dùng đường bao phổ và ảnh phổ trong tìm kiếm âm thanh](https://elib.vku.udn.vn/handle/123456789/1859).
- [Tài liệu NumPy về numpy.fft.fft](https://numpy.org/doc/stable/reference/generated/numpy.fft.fft.html).


## 8. Cập nhật: FFT–Euclidean theo hướng Log-STE, Pre-emphasis và L2

Đây là **phần mở rộng** so với chương trình FFT gốc ở các mục 1–7. Không xóa kết quả gốc và không gọi nhầm cấu hình đã cải tiến là “FFT gốc”.

### 8.1. Các thay đổi trong thuật toán

| Thành phần | FFT gốc (`bt1.py`) | Mở rộng (`BT1_Theo_Slide_Du_3_NFFT.py`) |
|---|---|---|
| Phân đoạn | RMS, ngưỡng tương đối −30 dB | Log-STE; lựa chọn phương pháp/ngưỡng trên Train-CV (cấu hình được chọn: thích nghi, 30 dB) |
| Vùng nguyên âm | Lấy 1/3 giữa vùng đã phát hiện | Giữ nguyên yêu cầu lấy 1/3 giữa |
| FFT và cửa sổ | Hamming 400 mẫu, hop 160; NFFT 512/1024/2048 | Giữ nguyên |
| Pre-emphasis | Không | Có thể áp dụng `y[n] = x[n] − 0.97 × x[n−1]` trước FFT |
| Chuẩn hóa L2 | Không | `F_L2 = F / max(||F||₂, ε)` trên vector FFT **đã trung bình M khung của từng file** |
| Vector mẫu | Trung bình vector các file Train theo nhãn | Trung bình các vector file **sau biến đổi đã chọn**, mỗi nhãn có 28 file Train |
| Chọn cấu hình | Không dùng Train-CV | **LOSO-CV** trên Train, 28 lượt; mỗi lượt 27 người tạo mẫu, 1 người kiểm tra |
| Test | So khớp Euclidean với 5 mẫu Train | Nạp mô hình Train đã lưu, suy luận riêng cho từng NFFT, **không huấn luyện lại trên Test** |

**Thứ tự đúng khi triển khai:** Train-CV → chọn cấu hình → huấn luyện lại 5 mẫu bằng toàn bộ 28 người Train → lưu mô hình → đọc 70 WAV Test → tính 5 khoảng cách Euclidean → xuất kết quả. **Log-STE là phép tính năng lượng để phân đoạn**, không phải phương pháp biến đổi vector phổ `log(1+FFT) + L2` trong một thử nghiệm khác.

### 8.2. Chạy lại Train và Test cho cả ba NFFT

Đặt `BT1_Theo_Slide_Du_3_NFFT.py` trong thư mục `bt1/`. Mở **PowerShell tại thư mục gốc** chứa `bt1/`, `Dataset_vowels/` và (nếu có) `.venv/`.

```powershell
# Bước 1: Train, lựa chọn tham số bằng Train-CV, lưu các mẫu cho ba NFFT
.\.venv\Scripts\python.exe .\bt1\BT1_Theo_Slide_Du_3_NFFT.py --dataset .\Dataset_vowels --output .\bt1\results --stage train

# Bước 2: Test – nạp mô hình đã lưu, không học lại từ Test
.\.venv\Scripts\python.exe .\bt1\BT1_Theo_Slide_Du_3_NFFT.py --dataset .\Dataset_vowels --output .\bt1\results --stage test
```

Nếu không dùng `.venv`, thay `.\.venv\Scripts\python.exe` bằng `python` sau khi cài `numpy scipy matplotlib`. **Phải chạy lệnh Train bằng phiên bản script ba NFFT trước khi chạy Test**, vì mô hình cũ có thể chưa lưu đầy đủ các cấu hình 1024/2048.

### 8.3. Kết quả Test của các cấu hình đã chạy

Dữ liệu: **140 WAV Train (28 người)**, **70 WAV Test (14 người độc lập)**; độ chính xác tính trên 70 file Test.

| Phương pháp | 512 | 1024 | 2048 |
|---|---:|---:|---:|
| **FFT gốc, RMS cũ** | 44/70 – **62,86%** | 44/70 – **62,86%** | 44/70 – **62,86%** |
| FFT tuyến tính + phân đoạn Log-STE | 56/70 – 80,00% | 56/70 – 80,00% | 56/70 – 80,00% |
| Log-STE + Pre-emphasis | 57/70 – 81,43% | 57/70 – 81,43% | 57/70 – 81,43% |
| Log-STE + L2 | 62/70 – 88,57% | 62/70 – 88,57% | 62/70 – 88,57% |
| **Log-STE + Pre-emphasis + L2** | **65/70 – 92,86%** | **65/70 – 92,86%** | **65/70 – 92,86%** |

**Ghi chú:** Bốn hàng cải tiến dùng cùng cấu hình phân đoạn Log-STE được chọn từ Train, để so sánh tác động của Pre-emphasis/L2. Dòng FFT gốc dùng cách phân đoạn RMS cũ nên không phải phép đối chứng chỉ thay duy nhất một tham số. Các số liệu này được ghi nhận trên dataset hiện có, không bảo đảm khả năng khái quát hóa trên người nói mới.

- **Train-CV cấu hình chọn:** **126/140 = 90,00%** (LOSO 28 lượt, không dùng Test để chọn).
- **Kết quả Test kết hợp:** **65/70 = 92,86%**, tăng **21 file đúng**, tương đương **+30,00 điểm phần trăm** so với FFT gốc.
- **NFFT:** 512, 1024, 2048 đều được huấn luyện/kiểm thử riêng. Accuracy trong phép thử này bằng nhau không có nghĩa ba vector FFT giống nhau.

### 8.4. File mô hình, bảng, biểu đồ và Output bổ sung

Tất cả đường dẫn dưới đây tính từ **`bt1/README.md`** (thư mục `bt1/`), sau khi chạy script mới:

| Tệp trong `results/bt1_follow_slides/` | Ý nghĩa |
|---|---|
| `00_frozen_train_model.npz` | Mô hình Train đã lưu (các vector mẫu, thông số và PCA từ Train) |
| `01_train_cv_all_configs.csv` | Kết quả Train-CV các cấu hình được khảo sát |
| `03_cv_heatmap.png` | Biểu đồ kiểm định chéo trên Train |
| `02_train_logste_segmentation.png` | Log-STE, vùng nguyên âm và 1/3 giữa |
| `05_five_raw_train_templates_nfft_512.png` (và 1024/2048) | Năm vector FFT mẫu của mỗi NFFT |
| `07_pre_emphasis_before_after.png` | Tín hiệu/phổ trước và sau Pre-emphasis |
| `08_l2_before_after.png` | Phổ FFT trước/sau chuẩn hóa L2 |
| `09_predictions_original_nfft_512.csv` (và 1024/2048) | Dự đoán từng file Test bằng FFT gốc |
| `11_all_12_methods_3_nfft_test_accuracy.csv` | **12 cấu hình = 3 NFFT × 4 chế độ FFT/Pre/L2/Pre+L2** |
| `11_predictions_pre_l2_nfft_512.csv` (và 1024/2048) | Dự đoán từng file Test của phương pháp kết hợp |
| `12_confusion_pre_l2_nfft_512.png` (và 1024/2048) | Ma trận nhầm lẫn riêng cho từng NFFT |
| `14_test_all_12_nfft_modes.png` | Biểu đồ so sánh 12 cấu hình trên Test |
| `13_all_70_test_predictions_comparison.csv` | So sánh dự đoán cả 70 file Test |
| `18_train_selected_each_nfft_test_accuracy.csv` | Cấu hình chọn theo Train-CV **riêng từng NFFT** và kết quả Test |
| `20_confusion_pre_l2_all_3_nfft.png` | Ba confusion matrix kết hợp trên cùng hình |

**Bốn Output của BT1** vẫn được đáp ứng: (1) dự đoán nhãn Đúng/Sai của mỗi file Test, (2) năm vector mẫu cùng trên đồ thị, (3) bảng Accuracy ba NFFT, (4) confusion matrix có chỉ ra lớp/cặp nhầm nổi bật.

### 8.5. Lưu ý khi nộp GitHub

- Chỉ commit mã nguồn/thư viện hướng dẫn và tài liệu được yêu cầu; không tự ý đưa lên GitHub dữ liệu WAV nhạy cảm hoặc bộ kết quả lớn nếu quy định môn học không yêu cầu.
- Các câu lệnh README chỉ chạy được khi repository thực sự có file `bt1/BT1_Theo_Slide_Du_3_NFFT.py`. README **không thay thế việc commit file Python này**.
- Trước khi nộp, kiểm tra `git log --oneline --all` và [lịch sử commit của repository](https://github.com/nhan1509/XLTN_CK/commits/main/) để đối chiếu GitHub ID với đóng góp thực tế của từng thành viên.
