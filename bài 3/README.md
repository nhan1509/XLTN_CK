# Bài 3 — Nhận dạng nguyên âm bằng MFCC và GMM-HMM

Chương trình nhận một tệp WAV chứa một nguyên âm và dự đoán `/a/`, `/e/`, `/i/`, `/o/` hoặc `/u/`.

## Chạy từ thư mục gốc của repo

Dùng Python 3.12. Tập dữ liệu mặc định nằm trong `Dataset_vowels/`, với `NguyenAmHuanLuyen-16k` và `NguyenAmKiemThu-16k`. Mỗi thư mục người nói chứa đúng năm tệp `a.wav`, `e.wav`, `i.wav`, `o.wav`, `u.wav`.

```powershell
python -m pip install -r "bài 3/requirements.txt"
python "bài 3/HMM_train.py" smoke
python "bài 3/HMM_train.py" train
python "bài 3/HMM_train.py" predict "Dataset_vowels/NguyenAmKiemThu-16k/32MTP/a.wav"
```

Đặt `--dataset` hoặc `--output` trước lệnh `smoke`, `train` hay `predict` để dùng đường dẫn khác. Lệnh `predict` đọc `models.npz` từ thư mục kết quả và in nhãn cùng năm điểm log-likelihood. Chế độ `smoke` huấn luyện năm mô hình với cấu hình `13/3/1`, dùng 120 file của 24 người và dự đoán 20 file của 4 người trong fold đầu.

Lệnh `train` mặc định dùng tối đa bốn tiến trình validation. Dùng `train --workers 1` để chạy tuần tự.

## Các bước thực hiện

1. Đổi âm thanh sang mono 16 kHz. Dùng năng lượng RMS theo khung với ngưỡng thấp hơn đỉnh 30 dB để cắt hai đầu, sau đó lấy một phần ba chính giữa. Thư mục Bài 2 chưa có mã nguồn, nên hai bước tiền xử lý được hiện thực trong `vowel_features.py` theo mô tả của đề. Hàm `mfcc_frames()` trả về ma trận `T × 13` theo thời gian. Bài 2 có thể lấy trung bình theo chiều thời gian từ chính ma trận này.
2. Tính 13 MFCC trên khung 25 ms, bước 10 ms. Nối delta bậc 1 để được `T × 26`, và nối thêm delta bậc 2 để được `T × 39`. Chuẩn hóa theo thống kê của phần train trong mỗi lượt. Mỗi nguyên âm có một `GMMHMM` trái sang phải, với hiệp phương sai đường chéo. Khi huấn luyện, truyền độ dài của từng chuỗi để HMM giữ đúng ranh giới giữa các tệp. Khi dự đoán, chọn HMM có log-likelihood lớn nhất cho cùng chuỗi đầu vào.
3. Dùng 28 người train và 14 người test theo bộ dữ liệu thực tế. Xáo trộn 28 mã người train với seed 42 rồi chia thành 7 fold, mỗi fold 4 người. Thử `13/26/39 × 3/4/5 × 1/2/3`, mỗi cấu hình dự đoán đủ 140 file validation qua 7 lượt. Nếu đồng hạng, ưu tiên ít thành phần Gaussian tổng cộng hơn, sau đó ít chiều MFCC hơn và ít trạng thái hơn.
4. Huấn luyện lại cấu hình thắng trên 140 file, mỗi HMM nhận 28 file cùng nhãn. Dùng năm mô hình đó để chấm riêng 70 file test.

## Tệp kết quả trong `bài 3/results/`

| Tệp | Nội dung |
|---|---|
| `smoke/validation_predictions.csv` | 20 dự đoán của cấu hình thử trên fold đầu |
| `folds.csv`, `validation.csv` | Danh sách người theo fold và bảng 27 cấu hình, có accuracy từng fold và tổng hợp |
| `test_predictions.csv`, `summary.json` | 70 dự đoán, nhãn thật, Đúng/Sai và năm điểm, kèm tổng hợp accuracy |
| `confusion_matrix.csv`, `confusion_matrix.png` | Ma trận `5 × 5`. Viền xanh lá đánh dấu ô nhận dạng đúng nhiều nhất, viền cam đánh dấu cặp nhầm nhiều nhất |
| `em_log_likelihood.csv`, `em_log_likelihood.png` | Log-likelihood theo vòng EM của năm HMM trong lần huấn luyện lại |
| `state_posterior.png` | Xác suất hậu nghiệm theo thời gian của các trạng thái trong HMM dự đoán cho một file test mẫu |
| `train_mfcc.npz`, `test_mfcc.npz` | Ma trận MFCC `T × 13` theo khóa `mã_người/tên_file.wav` |
| `models.npz` | Tham số của năm mô hình, cấu hình và thống kê chuẩn hóa để dự đoán trên WAV mới |

## Kết quả trên bộ dữ liệu trong repo

- Fold thử với cấu hình `13/3/1` đạt `15/20` file đúng (75,00%).
- Sau 7 fold, cấu hình `26/4/3` đứng đầu trong 27 cấu hình với `121/140` file đúng (86,43%).
- Sau khi huấn luyện lại, chương trình chấm đúng `59/70` file test (84,29%). `/a/` được nhận dạng đúng nhiều nhất với `14/14` file.
- Bốn cặp nhầm nhiều nhất đều có 2 file. Đó là `/e/ → /o/`, `/i/ → /u/`, `/o/ → /a/` và `/o/ → /u/`.
- HMM `/i/` chạy đến giới hạn 60 vòng EM. Số vòng của các HMM `/a/`, `/e/`, `/o/` và `/u/` lần lượt là 41, 36, 50 và 19.
