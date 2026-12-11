# Nhận dạng nguyên âm và tiếng nói rời rạc

| Thông tin | Nội dung |
| --- | --- |
| Tên học phần | Xử lý tiếng nói |
| Mã lớp học phần | `23NH14` |
| Tên đề tài (bài báo) | Nhận dạng nguyên âm không phụ thuộc người nói dùng đặc trưng MFCC và mô hình Markov ẩn |

## Thành viên nhóm

| Họ và tên | GitHub ID |
| --- | --- |
| Lê Xuân Bình | [@lexuanbinh367-commits](https://github.com/lexuanbinh367-commits) |
| Nguyễn Văn Hợp | [@vanhop2512](https://github.com/vanhop2512) |
| Nguyễn Hữu Nhân | [@nhan1509](https://github.com/nhan1509) |

Theo dõi đóng góp của nhóm qua [lịch sử commit](https://github.com/nhan1509/XLTN_CK/commits/main/) và [thống kê Contributors](https://github.com/nhan1509/XLTN_CK/graphs/contributors).

## Tổng quan và kết quả

Kho mã nguồn khảo sát ba cách nhận dạng năm nguyên âm tiếng Việt và mở rộng mô hình chuỗi sang nhận dạng 52 từ hoặc lệnh rời rạc.

| Thư mục | Phương pháp | Kết quả |
| --- | --- | --- |
| [BT1](bt1/README.md) | Phổ biên độ FFT và so khớp mẫu bằng khoảng cách Euclidean | FFT gốc đạt [44/70 (62,86%)](bt1/results/accuracy.csv) cho cả ba cỡ FFT. Cấu hình chọn bằng kiểm định chéo đạt 61/70 (87,14%) trên tập kiểm thử |
| [BT2](BT2/README.md) | MFCC 13 chiều, so khớp với mẫu trung bình hoặc các tâm K-means | [58/70 (82,86%)](BT2/ket_qua/accuracy.csv) với mẫu trung bình và 66/70 (94,29%) với K = 2 trên tập kiểm thử |
| [BT3](b%C3%A0i%203/README.md) | Chuỗi MFCC và một GMM-HMM cho mỗi nguyên âm | Cấu hình 13 chiều, 4 trạng thái, 1 Gaussian mỗi trạng thái đạt [124/140 (88,57%)](b%C3%A0i%203/results/full_train/validation.csv) khi kiểm định chéo và [66/70 (94,29%)](b%C3%A0i%203/results/full_train/summary.json) trên tập kiểm thử |
| [BT4](BT4/README.md) | Chuỗi MFCC 39 chiều và một GMM-HMM cho mỗi từ, có thí nghiệm kết hợp SVM | GMM-HMM cơ sở đạt [175/208 (84,13%)](BT4/ket_qua/model_selection.csv) trên tập chọn cấu hình. Bản kết hợp hai SVM đạt [146/208 (70,19%)](BT4/ket_qua/advanced_study/holdout/metrics.json) trên tập kiểm thử nội bộ |

## Dữ liệu

BT1–BT3 dùng các tệp WAV mono 16 kHz trong [`Dataset_vowels/`](Dataset_vowels/). Mỗi người nói có đủ năm tệp `a.wav`, `e.wav`, `i.wav`, `o.wav` và `u.wav`.

| Tập | Thư mục con | Số người nói | Số tệp WAV |
| --- | --- | ---: | ---: |
| Huấn luyện | `NguyenAmHuanLuyen-16k` | 28 | 140 |
| Kiểm thử | `NguyenAmKiemThu-16k` | 14 | 70 |

BT4 dùng 1.040 bản ghi của 20 người nói (A–T), mỗi người đọc đủ 52 từ. [`labels.csv`](BT4/labels.csv) ánh xạ mã từ `VC001`–`VC052` với nhãn văn bản. Dữ liệu huấn luyện đặt tại `BT4/data/train/`. Có thể chép WAV vào thư mục này hoặc tải theo hướng dẫn bên dưới. Tập kiểm thử chính thức dùng thư mục WAV riêng do giảng viên cung cấp.

## Cài đặt và chạy

Chạy các lệnh từ thư mục gốc của repo trong PowerShell. Dùng Python 3.12 cho BT1 và BT3, Python 3.11 cho BT2 và BT4. Mỗi bài dùng một môi trường riêng để cài đúng phiên bản trong `requirements.txt`.

### BT1 · Nhận dạng nguyên âm bằng phổ FFT

[`bt1/bt1.py`](bt1/bt1.py) phân đoạn theo RMS, lấy một phần ba giữa vùng nguyên âm, áp dụng cửa sổ Hamming và tính phổ với `N_FFT = 512, 1024, 2048`. Chương trình lấy trung bình phổ theo khung và theo người nói để tạo năm mẫu, sau đó chọn mẫu gần nhất bằng khoảng cách Euclidean.

Lượt chạy đầy đủ cũng khảo sát bốn cách biểu diễn phổ (gốc, L2, `log1p` và `log1p` + L2). Kiểm định chéo giữ riêng từng người nói trong tập huấn luyện chọn `N_FFT = 512` với `log1p` + L2 trong 12 tổ hợp. Cấu hình này đạt 126/140 (90,00%) qua kiểm định chéo và 61/70 (87,14%) khi kiểm thử.

```powershell
py -3.12 -m venv venv/bt1
.\venv\bt1\Scripts\python.exe -m pip install -r bt1/requirements.txt
.\venv\bt1\Scripts\python.exe bt1/bt1.py --dataset Dataset_vowels --output bt1/results
```

[`bt1/results/`](bt1/results/) lưu số liệu, dự đoán từng WAV, vector phổ và ma trận nhầm lẫn. Thí nghiệm chọn cấu hình ghi thêm vào `bt1/results/fft_euclidean_experiments/`. Dùng `--plots-only` để vẽ lại hình từ các tệp kết quả đã có.

### BT2 · Nhận dạng nguyên âm bằng MFCC và K-means

[`BT2/main.py`](BT2/main.py) dùng ngưỡng RMS thích ứng và lấy một phần ba giữa vùng nguyên âm. Phần cơ bản so vector MFCC trung bình của bản ghi với một mẫu cho mỗi nguyên âm. Phần nâng cao chạy K-means trên các vector MFCC từng khung của tập huấn luyện với K = 2, 3, 4, 5. K = 2 đạt số dự đoán đúng cao nhất trong bảng so sánh trên 70 tệp kiểm thử.

```powershell
py -3.11 -m venv venv/bt2
.\venv\bt2\Scripts\python.exe -m pip install -r BT2/requirements.txt
.\venv\bt2\Scripts\python.exe BT2/main.py --data Dataset_vowels --output BT2/ket_qua
```

[`BT2/ket_qua/`](BT2/ket_qua/) lưu kết quả theo K, dự đoán, ma trận nhầm lẫn và đồ thị so sánh với phương pháp cơ bản.

### BT3 · Nhận dạng nguyên âm bằng MFCC và GMM-HMM

[`HMM_train.py`](b%C3%A0i%203/HMM_train.py) giữ MFCC theo thứ tự khung. Chương trình thử 27 tổ hợp gồm 13, 26 hoặc 39 chiều, 3–5 trạng thái và 1–3 Gaussian mỗi trạng thái. Sau kiểm định chéo 7 phần theo người nói trên tập huấn luyện, chương trình huấn luyện lại năm mô hình trên toàn bộ 140 WAV. Khi nhận dạng, mô hình có log-likelihood lớn nhất quyết định nhãn.

```powershell
py -3.12 -m venv venv/bt3
.\venv\bt3\Scripts\python.exe -m pip install -r "bài 3/requirements.txt"
.\venv\bt3\Scripts\python.exe "bài 3/HMM_train.py" train
.\venv\bt3\Scripts\python.exe "bài 3/HMM_train.py" predict "Dataset_vowels/NguyenAmKiemThu-16k/32MTP/a.wav"
```

[`bài 3/results/full_train/`](b%C3%A0i%203/results/full_train/) lưu điểm chọn cấu hình, mô hình, ma trận nhầm lẫn, dự đoán từng WAV và log-likelihood qua các vòng EM.

### BT4 · Nhận dạng từ rời rạc bằng MFCC và GMM-HMM

[`BT4/main.py`](BT4/main.py) giữ toàn bộ vùng phát âm của từ và trích 39 đặc trưng gồm MFCC, delta và delta-delta. Cấu hình cơ sở được chọn trên 208 WAV của E, J, O, T. Sau khi chọn 5 trạng thái và 3 Gaussian mỗi trạng thái, chương trình huấn luyện lại 52 HMM trên đủ 1.040 WAV. Điểm Forward dùng để nhận dạng, còn Viterbi giải mã trạng thái để minh họa.

```powershell
py -3.11 -m venv venv/bt4
.\venv\bt4\Scripts\python.exe -m pip install -r BT4/requirements.txt
.\venv\bt4\Scripts\python.exe BT4/download_dataset.py
.\venv\bt4\Scripts\python.exe BT4/main.py train
.\venv\bt4\Scripts\python.exe BT4/main.py test --data "duong-dan-den-thu-muc-test"
```

Bỏ qua lệnh tải nếu WAV đã có trong `BT4/data/train/`. Lệnh `test` mặc định dùng `BT4/ket_qua/model.joblib` và xuất dự đoán, độ chính xác, ma trận nhầm lẫn cùng hình Viterbi vào `BT4/ket_qua/test/`.

Các thí nghiệm mở rộng so sánh những cấu hình sau trên cùng 208 WAV giữ riêng của D, I, N, S. Bốn người nói này thuộc gói dữ liệu huấn luyện và được giữ riêng trong mỗi lần chạy đối chiếu.

| Cấu hình | Đúng / Tổng | Độ chính xác |
| --- | ---: | ---: |
| [GMM-HMM với tiền xử lý robust](BT4/ket_qua/holdout_noi_bo/metrics.json) | 128/208 | 61,54% |
| [GMM-HMM + SVM](BT4/ket_qua/fusion_study/holdout/metrics.json) | 140/208 | 67,31% |
| [GMM-HMM + SVM tổng hợp + SVM theo quỹ đạo](BT4/ket_qua/advanced_study/holdout/metrics.json) | 146/208 | 70,19% |

Xem [README của BT4](BT4/README.md) để chạy lại phép chia nội bộ, thử nghiệm DTW và huấn luyện cấu hình kết hợp trên toàn bộ tập huấn luyện.
