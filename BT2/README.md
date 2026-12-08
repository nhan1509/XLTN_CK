# BT2 · Nhận dạng nguyên âm bằng MFCC

## Chạy chương trình

Dùng Python 3.11. Mở PowerShell tại thư mục `BT2`, rồi chạy:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

Mặc định chương trình đọc `../Dataset_vowels` và ghi vào `ket_qua`. Có thể đặt đường dẫn khác với `--data` và `--output`. Hai thư mục dữ liệu là `NguyenAmHuanLuyen-16k` và `NguyenAmKiemThu-16k`. Bên trong mỗi tập là thư mục mã người nói, chứa các tệp `a.wav`, `e.wav`, `i.wav`, `o.wav`, `u.wav`.

## Hai stage

1. Tách nguyên âm bằng RMS trên cửa sổ 25 ms, bước dịch 10 ms. Ngưỡng dựa trên mức RMS đỉnh và mức nền của bản ghi. Lấy 1/3 giữa vùng tìm được và trích 13 MFCC tĩnh từ 40 bộ lọc Mel, FFT 512. Mỗi bản ghi test được biểu diễn bằng trung bình các vector khung.
2. **Cơ bản.** Với mỗi nguyên âm, lấy trung bình các vector bản ghi train để tạo một mẫu. Tìm mẫu có khoảng cách Euclidean nhỏ nhất trong 5 mẫu.
3. **Nâng cao.** Với mỗi nguyên âm, chạy K-means trên tất cả các vector từng khung của tập train, riêng cho từng cấu hình K = 2, 3, 4, 5. Cố định seed 42 và dùng 10 lượt khởi tạo tâm. So khớp trực tiếp vector bản ghi test với 5K tâm bằng Euclidean. Nếu nhiều K bằng điểm trên test, dùng K nhỏ nhất cho hình so sánh.

K tốt nhất trong chương trình là K có accuracy cao nhất **trên tập kiểm thử được phát**, theo cách tổng hợp đề yêu cầu. Dữ liệu test chỉ đi vào bước đánh giá. Hai chiều MFCC[1] và MFCC[2] trong hình được cố định để minh họa. Nhận dạng dùng đủ 13 chiều.

## Kết quả xuất ra

Lần chạy trên gói dữ liệu hiện có dùng 140 WAV train từ 28 người và 70 WAV test từ 14 người. Số mẫu khác con số 105 mỗi tập ghi trong đề. Hai tập trong gói được giữ nguyên.

| Cấu hình | Đúng / Tổng | Độ chính xác |
|---|---:|---:|
| Cơ bản | 38 / 70 | 54,29% |
| Nâng cao, K = 2 | 56 / 70 | 80,00% |
| Nâng cao, K = 3 | 60 / 70 | 85,71% |
| Nâng cao, K = 4 | 59 / 70 | 84,29% |
| Nâng cao, K = 5 | 59 / 70 | 84,29% |

K = 3 có thêm 22 dự đoán đúng so với cơ bản, tăng 31,43 điểm phần trăm trên tập này.

| Tệp | Nội dung |
|---|---|
| `ket_qua/accuracy.csv` và `accuracy.png` | Số đúng, accuracy và chênh lệch so với cơ bản cho từng cấu hình. |
| `ket_qua/basic/` | Dự đoán từng tệp, ma trận nhầm lẫn, bảng và đồ thị 5 mẫu MFCC cơ bản. |
| `ket_qua/advanced/k2/` đến `advanced/k5/` | Dự đoán từng tệp, ma trận nhầm lẫn và các tâm MFCC từng cấu hình. |
| `ket_qua/best_vs_basic.csv` | Đối chiếu dự đoán của hai stage trên từng WAV. |
| `ket_qua/confusion_comparison.png` | Ma trận của phần cơ bản và K có accuracy cao nhất. Khung xanh đánh dấu ô đúng nhiều nhất, khung cam đánh dấu ô nhầm nhiều nhất nếu có. |
| `ket_qua/mfcc_2d.png` và `segmentation.png` | Hình hai hệ số MFCC gốc và minh họa tách vùng nguyên âm. |
| `ket_qua/advanced/kmeans_diagnostics.csv` và `inertia_by_k.png` | Số khung, số vòng lặp của lần khởi tạo tốt nhất và inertia cuối theo từng nguyên âm và K. |
