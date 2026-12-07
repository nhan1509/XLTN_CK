# BT1: Nhận dạng nguyên âm không phụ thuộc người nói bằng phổ FFT

- **Tên học phần:** [ĐIỀN TÊN HỌC PHẦN CHÍNH THỨC]
- **Lớp học phần:** [ĐIỀN MÃ LỚP HP CHÍNH THỨC]
- **Tên đề tài:** Nhận dạng nguyên âm không phụ thuộc người nói dùng đặc trưng phổ FFT.
- **Bài báo tham khảo theo đề:** Ninh Khánh Duy, Nguyễn Bình Thiên, *So Sánh Hai Phương Pháp Dùng Đường Bao Phổ Và Ảnh Phổ Trong Tìm Kiếm Âm Thanh*, CITA 2021. BT1 vận dụng mô hình trích đặc trưng và so khớp mẫu của bài báo; không phải tái hiện toàn bộ hệ thống tìm kiếm âm nhạc.
- **GitHub repository:** [ĐIỀN URL REPOSITORY CỦA NHÓM]

## Thành viên nhóm

| STT | Họ và tên | MSSV | GitHub ID | Phần việc thực hiện |
|---|---|---|---|---|
| 1 | [Họ tên] | [MSSV] | [username] | [Phần việc và các commit/PR liên quan] |
| 2 | [Họ tên] | [MSSV] | [username] | [Phần việc và các commit/PR liên quan] |
| 3 | [Họ tên] | [MSSV] | [username] | [Phần việc và các commit/PR liên quan] |

Thêm/bớt dòng theo số thành viên thực tế. Không suy ra mã lớp HP chỉ từ nhãn K23KTMT trong tên đề. Mỗi thành viên dùng tài khoản GitHub của mình khi đóng góp; liên kết phần việc với commit hoặc pull request để giảng viên theo dõi được tiến trình. Bản hướng dẫn này chưa có thông tin cá nhân của nhóm nên để ô điền, không phải một README đã hoàn tất thông tin nộp bài.

## 1. Phạm vi bài và dữ liệu sử dụng

Theo đề trang 2-3, BT1 có ba công đoạn chính:

1. Tìm vùng nguyên âm trong WAV và lấy một phần ba ở giữa vùng này.
2. Trích vector phổ FFT: trung bình các khung trong từng file, sau đó trung bình các file của cùng nguyên âm trong tập huấn luyện.
3. So vector của file kiểm thử với năm vector mẫu bằng khoảng cách Euclidean; chọn nhãn có khoảng cách nhỏ nhất.

Ba giá trị cần khảo sát là `N_FFT = 512, 1024, 2048`. Nhãn là `a`, `e`, `i`, `o`, `u`.

MFCC thuộc phần BT2. GMM-HMM, EM và đường hội tụ log-likelihood thuộc phần BT3/BT4. BT1 này không có vòng lặp EM, không ước lượng ma trận hiệp phương sai và không sinh đồ thị hội tụ giả.

### Dữ liệu sử dụng: `Dataset_vowels`

Dùng nguyên cách chia train/test trong hai thư mục của `Dataset_vowels/`:

| Tập | Thư mục | Số người | Số WAV | Số WAV mỗi nguyên âm |
|---|---|---:|---:|---:|
| Train | `NguyenAmHuanLuyen-16k` | 28 | 140 | 28 |
| Test | `NguyenAmKiemThu-16k` | 14 | 70 | 14 |

Đã kiểm tra WAV trong dataset: mỗi người có đủ năm nguyên âm, toàn bộ là mono 16 kHz PCM16, không trùng mã người giữa hai tập và không có file WAV trùng byte. Tổng số người là 42.

**Các kết quả trong bộ này được chạy trên chính dữ liệu và cách chia thư mục trên.** Chương trình đọc tự động số người và số file từ dataset, giữ nguyên thành viên của mỗi tập, dùng 28 người để xây mẫu và 70 file của 14 người còn lại để đánh giá.

## 2. Cách đưa vào repository và chạy

Bộ bổ sung này chứa README, thư mục `bai1/` và kết quả chạy trên dataset. Âm thanh dùng thư mục `Dataset_vowels/` đã có trong ZIP gốc, không tải thêm bộ dữ liệu từ Internet.

1. Giải nén ZIP gốc `XLTN_CK-main.zip`.
2. Chép thư mục `bai1/` trong bộ bổ sung vào thư mục gốc `XLTN_CK-main/`, cùng cấp với `Dataset_vowels/`.
3. Dùng README này làm README gốc hoặc ghép vào README hiện có; điền thông tin nhóm ở đầu.
4. Dùng **Python 3.12** (môi trường đã kiểm chứng), mở terminal ở thư mục gốc repository và chạy các lệnh dưới đây.

```bash
python -m pip install -r bai1/requirements.txt
python bai1/bt1.py --dataset Dataset_vowels --output bai1/results
```

Đường dẫn âm thanh có dạng:

| Ví dụ đường dẫn | Vai trò |
|---|---|
| `Dataset_vowels/NguyenAmHuanLuyen-16k/01MDA/a.wav` | Một file /a/ của một người train |
| `Dataset_vowels/NguyenAmKiemThu-16k/32MTP/a.wav` | Một file /a/ của một người test |
| `bai1/bt1.py` | Tiền xử lý, trích FFT, xây năm mẫu, đánh giá và vẽ hình |
| `bai1/requirements.txt` | Thư viện Python cần cài |
| `bai1/results/` | CSV, vector và hình minh họa được tạo lại sau mỗi lần chạy |

Các WAV có sample rate khác 16 kHz, nhiều kênh, không hợp lệ, chỉ có im lặng hoặc quá ngắn sẽ được báo lỗi rõ ràng để kiểm tra dữ liệu; không âm thầm bỏ file khỏi mẫu số accuracy.

## 3. Các lựa chọn triển khai của bản mẫu

Đề quy định thuật toán, số điểm FFT và phép so khớp; các tham số khung/cửa sổ/ngưỡng dưới đây là lựa chọn triển khai minh bạch, không phải toàn bộ đều là quy định bắt buộc của đề.

| Thành phần | Cấu hình |
|---|---|
| Sample rate | 16.000 Hz |
| Đọc WAV | Đổi mẫu PCM sang số thực, loại thành phần DC bằng cách trừ trung bình cả WAV |
| Khung RMS/FFT | 25 ms = 400 mẫu |
| Bước khung | 10 ms = 160 mẫu |
| Ngưỡng phân đoạn | RMS lớn nhất nhân `10**(-30/20)` |
| Biên nguyên âm | Từ khung đầu tiên đến khung cuối cùng vượt ngưỡng |
| Vùng ổn định | Một phần ba giữa của vùng nguyên âm đã phát hiện |
| Cửa sổ FFT | Hamming, dài 400 mẫu |
| FFT | Toàn bộ 512, 1024 hoặc 2048 phần tử |
| Đặc trưng | Biên độ `abs(FFT)`; không lấy trung bình số phức |
| Tổng hợp trong file | Trung bình cộng các vector của khung đầy đủ nằm trong vùng ổn định |
| Tổng hợp trong lớp | Trung bình cộng vector file của từng người, trọng số bằng nhau |
| Phân loại | Nhãn có khoảng cách Euclidean nhỏ nhất tới năm vector mẫu |
| Chuẩn hóa thêm | Không dùng log, chuẩn hóa RMS/peak, L2 hay StandardScaler trong baseline |

Ngưỡng -30 dB là một cách bắt đầu thực dụng để quan sát dữ liệu, không được khẳng định tối ưu. Cần xem hình phân đoạn trên các file train, nghe các trường hợp lạ, rồi cố định cách làm trước khi đánh giá test. Cách dùng biên đầu/cuối phù hợp giả thiết một nguyên âm nằm giữa hai khoảng lặng; tiếng động ở đầu/cuối hoặc nhiều đoạn nói sẽ cần xử lý thêm.

## 4. Làm từng bước và kiểm tra kết quả trung gian

### Bước 1: Kiểm tra dữ liệu và nhãn

Lấy mã người từ tên thư mục và nhãn chuẩn từ tên WAV. Nhãn chuẩn chỉ được dùng để gom mẫu train hoặc để chấm kết quả test; không truyền tên file vào phép dự đoán.

Mỗi người phải có `a.wav`, `e.wav`, `i.wav`, `o.wav`, `u.wav`. Các mã người ở train/test phải tách biệt. Không chia ngẫu nhiên khung của cùng một người sang cả hai phía rồi kết luận nhận dạng không phụ thuộc người nói.

Nếu muốn điều chỉnh ngưỡng hoặc cách chuẩn hóa, chia validation theo **người nói trong tập train**. Chỉ sau khi chốt cấu hình mới xây mẫu trên toàn bộ train và chấm test. Riêng việc chọn confusion matrix có accuracy cao nhất trong ba NFFT thực hiện đúng cách trình bày của đề; nó không cho phép tiếp tục tối ưu mọi tham số theo test.

### Bước 2: Phân đoạn nguyên âm và lấy một phần ba giữa

Tính RMS cho từng khung:

`rms[m] = sqrt(mean(frame[m] ** 2))`

Chọn khung vượt ngưỡng. Nếu vùng nguyên âm là đoạn chỉ số `[s, e)` với độ dài `L=e-s`, vùng ổn định được lấy là:

```python
stable_start = s + L // 3
stable_end = s + 2 * L // 3
stable = audio[stable_start:stable_end]
```

Không lấy một phần ba giữa của toàn bộ WAV: khoảng lặng hai đầu có thể dài khác nhau. Hình phân đoạn phải thể hiện được cả hai biên nguyên âm và cả hai biên đoạn giữa.

### Bước 3: Chia vùng ổn định thành khung và tính FFT

Giữ cố định khung 400 mẫu và bước 160 mẫu ở cả ba lần khảo sát. Nếu vùng ổn định có `L_stable` mẫu thì số khung đầy đủ là:

`M = 1 + (L_stable - 400) // 160`

Chỉ dùng khung đầy đủ; không đặt thêm padding ở hai đầu đoạn nói khi chia khung. Việc zero-padding FFT từ 400 lên NFFT được thực hiện riêng bởi hàm FFT.

```python
starts = range(0, len(stable) - 400 + 1, 160)
frames = np.stack([stable[s:s + 400] for s in starts])
windowed = frames * np.hamming(400)[None, :]
frame_spectra = np.abs(np.fft.fft(windowed, n=n_fft, axis=1))
file_vector = frame_spectra.mean(axis=0)
```

`frame_spectra` có kích thước `M × N_FFT`, `file_vector` có kích thước `N_FFT`. Đọc tài liệu NumPy về `fft`: khi NFFT lớn hơn chiều dài đầu vào, hàm bổ sung số 0. Không đặt `frame_length = n_fft` trong thí nghiệm này, vì khi đó vừa thay lưới FFT vừa thay thời lượng khung.

Giữ đúng thứ tự `mean(abs(FFT))`. Phép `abs(mean(FFT))` có thể làm các hệ số phức triệt tiêu do khác pha giữa những khung và không phải phổ biên độ trung bình được sử dụng ở đây.

Với `fs=16000`, bước lưới FFT `fs/NFFT` lần lượt là 31,25 Hz; 15,625 Hz; 7,8125 Hz. Tăng NFFT bằng zero-padding lấy mẫu phổ dày hơn, không bổ sung thời gian quan sát và không bảo đảm accuracy tăng.

`np.fft.rfft` trả về NFFT/2+1 phần tử khi NFFT chẵn: 257, 513 hoặc 1025. Baseline dùng `fft` đầy đủ để khớp yêu cầu số chiều 512/1024/2048 của đề. Khi vẽ phổ, chỉ hiển thị nửa không âm để dễ đọc, nhưng classifier vẫn sử dụng toàn bộ vector.

### Bước 4: Xây năm vector mẫu từ tập train

Với một nguyên âm `c`, mỗi người đóng góp đúng một `file_vector` sau khi đã lấy trung bình các khung của họ:

```python
prototype_c = np.stack(vectors_of_vowel_c).mean(axis=0)
```

Với dataset này, có 28 vector người để tạo mẫu cho mỗi nguyên âm. Kết quả cuối cùng là ma trận năm mẫu, kích thước `5 × N_FFT`, theo thứ tự `a, e, i, o, u`.

**Không gộp tất cả khung của mọi người rồi lấy một trung bình duy nhất.** Làm vậy khiến người có nhiều khung hơn được trọng số lớn hơn, khác phép trung bình theo người của đề.

Ví dụ với hai người: người thứ nhất có 10 khung, người thứ hai có 40 khung. Cách của đề cho mỗi người trọng số 1/2; cách gộp khung cho trọng số lần lượt 1/5 và 4/5.

### Bước 5: Dự đoán từng file test

File test trải qua cùng quy trình phân đoạn, lấy đoạn giữa, chia khung, FFT và lấy trung bình để có vector `v`.

```python
distances = np.linalg.norm(prototypes - v[None, :], axis=1)
prediction = labels[np.argmin(distances)]
```

Chỉ sau khi dự đoán mới so `prediction` với nhãn đúng lấy từ tên file. Ghi đủ tên file, người nói, nhãn đúng, nhãn dự đoán, Đúng/Sai và năm khoảng cách. Như vậy khi một mẫu bị nhầm có thể mở lại đúng WAV và xem hai mẫu đang gần nhau ra sao.

### Bước 6: Lặp ba NFFT và tính accuracy

`accuracy = số file dự đoán đúng / số file test thực tế × 100%`

Đơn vị chấm điểm là **file WAV**, không phải khung. Với dataset này, mẫu số là 70, gồm 14 file cho mỗi nguyên âm. Chương trình lấy mẫu số từ số file test thực tế đã đọc.

## 5. Hình minh họa nên đưa vào báo cáo và slide

| Hình | Dữ liệu thể hiện | Điều nên giải thích khi trình bày |
|---|---|---|
| Waveform và RMS | Một WAV train, vùng nguyên âm, đoạn giữa, ngưỡng | Chương trình lấy đúng phần phát âm để trích đặc trưng thế nào |
| Năm đường phổ mẫu | Năm vector đại diện cùng một đồ thị | Năm nguyên âm có phân bố năng lượng theo tần số khác nhau ra sao |
| Scatter hai chiều FFT | Mỗi file train một điểm, màu theo nhãn, dấu sao là mẫu lớp | Độ phân tán theo người và sự chồng lấn giữa các lớp |
| Bảng/cột accuracy | Ba giá trị NFFT | Kết quả thực nghiệm khi chỉ thay số điểm FFT |
| Confusion matrix | Nhãn đúng theo hàng, nhãn dự đoán theo cột | Nguyên âm đúng nhiều nhất, nguyên âm sai nhiều nhất, cặp nhầm nhiều nhất |

### Vẽ đúng hai chiều FFT theo gợi ý của giảng viên

Chọn minh họa cố định `N_FFT=1024`, tọa độ `p=32`, `q=96` theo chỉ số Python bắt đầu từ 0. Hai tọa độ tương ứng 500 Hz và 1500 Hz vì `f[k]=k*16000/1024`.

```python
p, q = 32, 96
for c in labels:
    mask = y_train == c
    plt.scatter(X_train[mask, p], X_train[mask, q], label=c, alpha=0.65)
plt.xlabel('Biên độ FFT[32], tần số 500 Hz')
plt.ylabel('Biên độ FFT[96], tần số 1500 Hz')
plt.legend()
```

Với `N_FFT=1024`, `X_train` có kích thước `140 × 1024`; hình có 140 điểm, gồm 28 điểm cho mỗi nguyên âm. Hai tọa độ này được chọn sẵn để minh họa, không tối ưu theo nhãn test.

Hai trục là **biên độ tại hai tần số cố định**, không phải hai tần số formant F1/F2. Hai chiều có thể chồng lấn mạnh dù khoảng cách trong đủ N chiều vẫn có ích. Không chỉnh dữ liệu để ép năm màu thành năm cụm tách biệt và không chỉ vẽ năm dấu sao rồi kết luận đã chứng minh khả năng phân biệt mọi người nói.

Có thể bổ sung PCA hoặc spectrogram khi cần, nhưng phải ghi rõ chúng là hình bổ sung. PCA tạo tổ hợp nhiều chiều, không đồng nghĩa với lấy trực tiếp hai phần tử của vector như minh họa trên.

### Cách đọc confusion matrix

Hàng là nhãn đúng; cột là nhãn dự đoán. Đường chéo biểu thị các file đúng. Tổng toàn ma trận phải bằng số file test; tổng đường chéo phải bằng số file đúng trong bảng accuracy. Với dataset cân bằng này, mỗi hàng có 14 file và tổng toàn ma trận là 70 file.

Nên phân biệt ba câu hỏi: nguyên âm nào có nhiều mẫu đúng nhất (đường chéo lớn nhất), nguyên âm nào sai nhiều nhất (tổng hàng trừ đường chéo lớn nhất), và nhầm cụ thể từ âm nào sang âm nào nhiều nhất (ô ngoài đường chéo lớn nhất). Nếu đồng hạng, nêu đầy đủ các trường hợp.

## 6. Kết quả trên dataset và các file đầu ra

<!-- RESULTS_TABLE:START -->
Kết quả thực hiện trên **140 file train của 28 người và 70 file test của 14 người**, cấu hình ở mục 3:

| NFFT | Số chiều | Số file đúng / tổng test | Accuracy |
|---:|---:|---:|---:|
| 512 | 512 | 44/70 | 62.86% |
| 1024 | 1024 | 44/70 | 62.86% |
| 2048 | 2048 | 44/70 | 62.86% |

Ba cấu hình có cùng số file đúng và cùng ma trận nhầm lẫn. Chọn NFFT 512 để trình bày ma trận vì quy tắc đồng hạng ưu tiên số điểm nhỏ hơn. Không kết luận 2048 phải tốt hơn 512 chỉ vì có nhiều phần tử.

| Nhãn đúng / dự đoán | /a/ | /e/ | /i/ | /o/ | /u/ | Tổng |
|---|---:|---:|---:|---:|---:|---:|
| /a/ | 7 | 0 | 4 | 3 | 0 | 14 |
| /e/ | 0 | 8 | 4 | 2 | 0 | 14 |
| /i/ | 0 | 0 | 12 | 0 | 2 | 14 |
| /o/ | 1 | 2 | 2 | 9 | 0 | 14 |
| /u/ | 0 | 0 | 6 | 0 | 8 | 14 |

- /i/ đúng nhiều nhất: **12/14 file**.
- /a/ có tổng số file sai nhiều nhất: **7/14 file**.
- Cặp nhầm có hướng lớn nhất: **/u/ thành /i/, 6 file**.
- Tổng đường chéo: **44**; tổng toàn ma trận: **70**.

Hình thực tế có trong bộ kết quả:

![Phân đoạn và một phần ba giữa](bai1/results/segmentation_example.png)

![Hai chiều FFT: toàn bộ dữ liệu và phần phóng to](bai1/results/scatter_2d_nfft_1024.png)

Hình scatter có toàn bộ phạm vi ở bên trái và vùng phóng to ở bên phải. Phần phóng to chỉ đổi giới hạn trục để đọc các điểm dày; không xóa điểm ngoại lệ khỏi hình toàn cảnh hay thay đổi dữ liệu dùng để phân loại.

![Ma trận nhầm lẫn BT1](bai1/results/confusion_matrix_best.png)
<!-- RESULTS_TABLE:END -->

Giữ nguyên bước tiền xử lý cho cả ba NFFT. Confusion matrix trình bày trường hợp có accuracy quan sát cao nhất theo yêu cầu đề; nếu đồng hạng thì chọn NFFT nhỏ nhất. Đây không phải kết luận rằng NFFT đó là tối ưu trên mọi dữ liệu.

<!-- OUTPUT_TABLE:START -->
| Tệp trong `bai1/results/` | Nội dung |
|---|---|
| `accuracy.csv` | Ba NFFT, số chiều, số người, số file đúng/tổng và accuracy |
| `predictions_nfft_512.csv`, `predictions_nfft_1024.csv`, `predictions_nfft_2048.csv` | Kết quả từng file và năm khoảng cách; `correct=1` là đúng, `0` là sai |
| `features_nfft_512.npz`, `features_nfft_1024.npz`, `features_nfft_2048.npz` | Vector train/test, nhãn, mã người, đường dẫn, năm mẫu và khoảng cách dự đoán |
| `manifest.csv` | Danh sách WAV, thời lượng, biên nguyên âm/đoạn giữa, số khung và SHA-256 |
| `summary.json` | Cấu hình, môi trường chạy, bộ chia, độ chính xác và các lớp/cặp nhầm nổi bật |
| `segmentation_example.png` | Waveform + RMS, vùng nguyên âm và một phần ba giữa |
| `prototypes_nfft_512.png`, `prototypes_nfft_1024.png`, `prototypes_nfft_2048.png` | Năm mẫu nguyên âm trên một đồ thị cho mỗi NFFT |
| `scatter_2d_nfft_1024.png` | Hai tọa độ FFT 500/1500 Hz của các file train, toàn cảnh và phần phóng to |
| `accuracy_comparison.png` | Biểu đồ so sánh ba NFFT |
| `confusion_matrix_best.csv`, `confusion_matrix_best.png` | Ma trận được chọn để báo cáo; hình đánh dấu lớp đúng nhất, lớp sai nhất và cặp nhầm nhất |
| `confusion_matrix_nfft_512.csv`, `confusion_matrix_nfft_1024.csv`, `confusion_matrix_nfft_2048.csv` | Ma trận của từng cấu hình để đối chiếu |

Đọc lại vector bằng NumPy, không cần bật pickle:

```python
import numpy as np
z = np.load('bai1/results/features_nfft_1024.npz', allow_pickle=False)
print(z['X_train'].shape)   # (140, 1024) trên Dataset_vowels
print(z['X_test'].shape)    # (70, 1024)
print(z['prototypes'].shape)  # (5, 1024)
```
<!-- OUTPUT_TABLE:END -->

Các vector số được lưu để người khác có thể kiểm tra và vẽ lại; CSV là bằng chứng cho các con số trên slide. Tham số, số người/file và môi trường chạy nằm trong `summary.json`. Kết quả 84,29% có sẵn ở thư mục bài 3 của ZIP gốc thuộc MFCC + GMM-HMM, không được dùng để báo cáo accuracy cho BT1.

## 7. Diagonal covariance và EM áp dụng ở đâu?

Trong phần có GMM/GMM-HMM, `covariance_type="diag"` có nghĩa là mỗi Gaussian chỉ ước lượng phương sai của từng chiều; các phần tử hiệp phương sai ngoài đường chéo bằng 0. Với D chiều, covariance đầy đủ có D(D+1)/2 tham số tự do, còn covariance chéo có D tham số. Ví dụ D=13 cho 91 và 13 tham số covariance trên mỗi Gaussian. Các tham số vector trung bình và trọng số trộn vẫn phải được học.

Giả định độc lập được áp dụng bên trong từng Gaussian (có điều kiện theo thành phần/trạng thái), không chứng minh toàn bộ dữ liệu FFT/MFCC độc lập và không nhất thiết làm các chiều của phân phối hỗn hợp độc lập. Với dữ liệu thực, các chiều phổ có thể tương quan; đây là giả định giảm số tham số.

Đường EM log-likelihood có ý nghĩa khi có quá trình học lặp thực sự. Trong GMM, nên gọi các nhóm phân phối là thành phần Gaussian; trạng thái là thuật ngữ của HMM. Một hình xác suất trạng thái HMM theo thời gian của một WAV cũng khác hình tham số Gaussian thay đổi qua các vòng EM. BT1 chỉ cần các hình ở mục 5.

## 8. Gợi ý trình bày và kiểm tra trước khi nộp

Đề trang 1 yêu cầu trình bày cách làm từng bước và kết quả bằng hình, số liệu; không dành bài trình bày để chép lý thuyết. Phần BT1 nên có:

1. Một hình phân đoạn: chỉ rõ WAV nào, biên nguyên âm nào, đoạn giữa nào.
2. Một hình năm vector phổ: nói rõ đã trung bình khung rồi trung bình người.
3. Một scatter hai chiều: giải thích mỗi điểm là một file, hai trục là gì và vùng nào còn chồng lấn.
4. Bảng ba NFFT và confusion matrix của trường hợp được chọn: chỉ rõ mẫu số và các cặp nhầm.

Checklist:

- [ ] Đã điền tên học phần, mã lớp HP, đề tài và danh sách thành viên kèm GitHub ID ở đầu README.
- [ ] Giữ nguyên cách chia thư mục của dataset: 28 người/140 file train, 14 người/70 file test.
- [ ] Train/test tách người nói; mỗi người có đủ năm nguyên âm.
- [ ] Đoạn giữa được cắt sau khi tìm vùng nguyên âm.
- [ ] Vector FFT là magnitude; lấy trung bình hai cấp đúng thứ tự.
- [ ] Đã chạy đầy đủ NFFT 512, 1024, 2048; giữ cố định khung và tiền xử lý.
- [ ] Có CSV dự đoán từng file, đủ năm khoảng cách và Đúng/Sai.
- [ ] Có năm vector trên cùng đồ thị và scatter hai tọa độ FFT.
- [ ] Confusion matrix, accuracy và số dòng dự đoán khớp nhau; đánh dấu các trường hợp đúng/nhầm nhiều nhất.
- [ ] Báo cáo ghi đúng kết quả đã chạy, cấu hình, số lượng dữ liệu và giới hạn của baseline.
- [ ] Repo có dữ liệu, mã nguồn, hướng dẫn cài/chạy và lịch sử đóng góp thực tế.

Theo lịch ghi trong đề được cung cấp: chia sẻ repo cho giảng viên từ 07:00 đến 17:00 ngày 11/12/2026; link nộp mở 20:00 ngày 11/12/2026 và đóng sau 5 phút. Sản phẩm gồm báo cáo PDF tối đa 20 trang, tệp văn bản chứa link GitHub, slide PDF và bản cứng báo cáo theo yêu cầu đề. Nhóm cần theo thông báo mới hơn của giảng viên nếu lịch thay đổi.

## 9. Tài liệu đối chiếu

1. Đề *K23KTMT - Yêu cầu bài thi CK - Phân tích phổ và nhận dạng tiếng nói*, trang 1 về nộp bài/trực quan hóa, trang 2-3 về BT1, trang 6 về MFCC và HMM/EM.
2. *Chapter6 - SPEECH SIGNAL PROCESSING*, trang PDF 12-13 về khung ngắn, 21 và 24 về năng lượng/ngưỡng phân đoạn, 53 về cửa sổ và FFT.
3. *Hands-on lab on Speech Processing - Frequency-domain processing (2021)*, trang 4-5: Hamming và `abs(fft(...))`.
4. Ninh Khánh Duy, Nguyễn Bình Thiên, *So Sánh Hai Phương Pháp Dùng Đường Bao Phổ Và Ảnh Phổ Trong Tìm Kiếm Âm Thanh*, CITA 2021, mục 2 về trích đặc trưng và so khớp mẫu.
5. [NumPy: numpy.fft.fft](https://numpy.org/doc/stable/reference/generated/numpy.fft.fft.html).
6. [NumPy: numpy.fft.rfft](https://numpy.org/doc/stable/reference/generated/numpy.fft.rfft.html).
7. [scikit-learn: GaussianMixture](https://scikit-learn.org/stable/modules/generated/sklearn.mixture.GaussianMixture.html), để đối chiếu ý nghĩa của `covariance_type="diag"` cho phần mở rộng.
