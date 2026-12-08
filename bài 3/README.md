# Bài 3 — Nhận dạng nguyên âm bằng MFCC và GMM-HMM

Bài 3 nhận diện năm nguyên âm `/a/`, `/e/`, `/i/`, `/o/`, `/u/`. Mỗi lượt huấn luyện thử đủ 27 cấu hình MFCC và GMM-HMM trước khi chọn mô hình cuối.

## Chạy từ thư mục gốc

Dùng Python 3.12. Tập dữ liệu mặc định nằm trong `Dataset_vowels/`. Mỗi thư mục người nói chứa năm tệp `a.wav`, `e.wav`, `i.wav`, `o.wav`, `u.wav`.

```powershell
python -m pip install -r "bài 3/requirements.txt"
python "bài 3/HMM_train.py" train
python "bài 3/HMM_train.py" predict "Dataset_vowels/NguyenAmKiemThu-16k/32MTP/a.wav"
```

Chạy `HMM_train.py` trực tiếp hoặc dùng lệnh `train` đều thực hiện quy trình dưới đây. Lệnh `predict` dùng mô hình đã lưu trong thư mục kết quả. Đặt `--dataset` hoặc `--output` trước lệnh để dùng đường dẫn khác.

## Xử lý tín hiệu

Đọc WAV mono 16 kHz và tính RMS trên khung 25 ms với bước 10 ms. Dùng ngưỡng RMS theo từng file như Bài 2, chọn cụm khung có tổng bình phương RMS lớn nhất và lấy một phần ba ở giữa. Tính 13 MFCC theo từng khung với FFT 512 điểm, 40 bộ lọc Mel và `center=False`. Giữ thứ tự khung và tính thêm delta bậc 1, bậc 2 để có các chuỗi đặc trưng 13, 26 hoặc 39 chiều.

## Chọn cấu hình và kiểm thử

1. Trên tập train, chia theo người nói thành 7 fold. Với bộ dữ liệu 28 người, mỗi lượt huấn luyện 24 người và chấm 4 người còn lại.
2. Thử `13/26/39` chiều × `3/4/5` trạng thái × `1/2/3` Gaussian mỗi trạng thái. Chọn cấu hình có số dự đoán đúng cao nhất qua các fold. Nếu đồng điểm, ưu tiên ít thành phần Gaussian tổng cộng hơn, sau đó ít chiều đặc trưng và ít trạng thái hơn.
3. Huấn luyện lại năm HMM với cấu hình thắng trên toàn bộ 28 người. Mỗi HMM dùng 28 file của một nguyên âm. Sau đó chấm 70 file của 14 người trong thư mục test riêng.

## Kết quả

Trên bộ dữ liệu trong repo, cấu hình `13/4/1` đạt **124/140 (88,57%)** qua 7 fold. Sau khi huấn luyện lại trên đủ 140 file, mô hình dự đoán đúng **66/70 file test (94,29%)**. Tệp đầu ra nằm trong `bài 3/results/full_train/`.

| Tệp | Nội dung |
|---|---|
| `folds.csv`, `validation.csv`, `validation_accuracy.png` | Danh sách người theo fold, điểm 27 cấu hình và hình so sánh |
| `ket_qua.txt`, `summary.json`, `test_predictions.csv` | Độ chính xác và kết quả từng file test |
| `confusion_matrix.csv`, `confusion_matrix.png` | Ma trận nhầm lẫn và các ô được tô nổi |
| `em_log_likelihood.csv`, `em_log_likelihood.png` | Log-likelihood qua các vòng EM của năm HMM |
| `segmentation.png`, `state_posterior.png` | Phân đoạn tín hiệu và xác suất trạng thái của file mẫu |
| `models.npz`, `train_mfcc.npz`, `test_mfcc.npz` | Mô hình đã huấn luyện và các chuỗi MFCC |
