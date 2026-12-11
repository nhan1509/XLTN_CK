# BT4 · Nhận dạng tiếng nói rời rạc bằng MFCC và GMM-HMM

Chương trình nhận dạng 52 từ/lệnh, mỗi tệp WAV chứa một từ. Bảng `labels.csv` dùng số cuối tên tệp để tra mã `VC001`–`VC052` từ TextLabels. Ví dụ `A01.wav` có nhãn **Chủ**. Dữ liệu huấn luyện gồm 20 người A–T và 1.040 WAV. Repo đính kèm tập kiểm thử chính thức do giảng viên cung cấp.

[Thư mục dữ liệu do GV cung cấp](https://drive.google.com/drive/folders/1cI1Osib9oFyVJT878WEDKrw-AWsg-YIc?usp=sharing)

## Chạy kiểm thử sau khi clone

Repo đã có WAV và mô hình được chốt. Dùng **Python 3.11**. Trên PowerShell, chạy từ thư mục gốc của repo.

```powershell
cd BT4
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe test_bt4.py
```

Trên Linux hoặc macOS, thay hai lệnh dùng `.\.venv\Scripts\python.exe` bằng `.venv/bin/python` và dùng `python3.11 -m venv .venv` để tạo môi trường.

| Thư mục | Nội dung |
|---|---|
| `data/train/` | 1.040 WAV của 20 người nói A–T. |
| `data/test/` | 260 WAV kiểm thử chính thức của U, V, X, Y, Z. |
| `ket_qua/improved_no_leak/` | Mô hình dùng chung và tệp chốt trọng số của cấu hình cuối. |
| `ket_qua/seed_study/` | 5 mô hình seed 42–46 và danh sách mã băm đã chốt. |

Lệnh mặc định gộp điểm lớp từ năm mô hình cải tiến và đánh giá trên `data/test/`. Kết quả đã đối chiếu là **206/260 WAV đúng (79,23%)**. Mô hình được huấn luyện bằng A–T. Trước khi suy luận, chương trình đối chiếu mã người nói và kiểm tra nội dung âm thanh giải mã trùng với train.

Chỉ định một bộ WAV có nhãn khác, thư mục đầu ra mới hoặc số tiến trình suy luận nếu cần.

```powershell
.\.venv\Scripts\python.exe test_bt4.py "D:\du-lieu\test" --output "ket_qua\test_giang_vien\lan_1" --jobs 2
.\.venv\Scripts\python.exe test_bt4.py data/test --model baseline
```

Giữ nguyên hậu tố hai chữ số chỉ mã từ và mã người nói ở thư mục cha hoặc tiền tố tên WAV. Theo mặc định, mỗi lần chạy tạo thư mục riêng dưới `ket_qua/test_giang_vien/`.

| Tệp xuất | Nội dung |
|---|---|
| `predictions.csv`, `metrics.json` | Nhãn thật, nhãn dự đoán từng WAV và độ chính xác tổng hợp. |
| `confusion_matrix.csv`, `confusion_matrix.png` | Ma trận nhầm lẫn 52 × 52 theo mã từ. |
| `viterbi.csv`, `viterbi.png` | Đường trạng thái tối ưu cho 5 WAV chọn ngẫu nhiên. Với ensemble, mô hình seed 42 giải mã HMM của nhãn do ensemble chọn. |
| `bao_cao_test.json` | Số đúng theo từng người, các cặp từ nhầm nhiều nhất và danh sách WAV minh họa. |
| `seed_metrics.json`, `accuracy_by_seed.csv`, `convergence.csv` | Thống kê theo seed và theo số mô hình đã gộp trong lần chạy ensemble. |

## Huấn luyện lại

Chạy từ `BT4/`. Dùng thư mục đầu ra mới trong mỗi lần huấn luyện.

```powershell
.\.venv\Scripts\python.exe main.py train --output ket_qua/retrained/baseline
.\.venv\Scripts\python.exe improved_bt4.py train --output ket_qua/retrained/improved
.\.venv\Scripts\python.exe bt4_seed_study.py --best ket_qua/retrained/improved train --seed-count 5 --jobs 4 --output ket_qua/retrained/seeds
.\.venv\Scripts\python.exe bt4_seed_study.py --best ket_qua/retrained/improved test --frozen ket_qua/retrained/seeds --data data/test --output ket_qua/retrained/test
```

`improved_bt4.py train` chọn trọng số trong tập A–T. Bước huấn luyện theo seed cũng chỉ đọc `data/train/`. Nếu cần khôi phục WAV huấn luyện, chạy `download_dataset.py` để tải từ Drive và kiểm tra tệp theo manifest.

## Quy trình thực nghiệm

1. Đọc WAV mono ở 16 kHz. Tách khoảng lặng bằng RMS 25 ms, bước dịch 10 ms. Giữ vùng phát âm trội, nối qua khoảng hụt tối đa 120 ms và chừa 30 ms đệm ở hai đầu. Dùng toàn bộ vùng từ để giữ sự chuyển tiếp giữa các âm.
2. Trích 13 MFCC tĩnh, 13 delta và 13 delta-delta cho mỗi khung. Chuẩn hóa từng chiều bằng thống kê được tính trên phần huấn luyện tương ứng. Mỗi bản ghi được giữ dưới dạng chuỗi vector 39 chiều.
3. Giữ riêng E, J, O, T làm validation, tương ứng 208 WAV. Dùng 832 WAV của 16 người còn lại để thử 9 cấu hình gồm 3, 4, 5 trạng thái và 1, 2, 3 Gaussian mỗi trạng thái. Mỗi cấu hình học một HMM trái sang phải cho mỗi từ. Khởi tạo phân bố phát xạ bằng các phân đoạn theo thời gian. Hiệp phương sai đường chéo được áp dụng cho từng thành phần Gaussian. EM chạy tối đa 20 vòng.
4. Dự đoán bằng log-likelihood Forward lớn nhất trong 52 mô hình. Chọn theo số WAV validation đúng, ưu tiên ít trạng thái rồi ít Gaussian nếu bằng điểm. Huấn luyện lại 52 mô hình bằng cấu hình đã chọn trên đủ 1.040 WAV. Viterbi được dùng riêng để giải mã chuỗi trạng thái của mô hình dự đoán và vẽ minh họa.

## Kết quả và hình minh họa

Độ chính xác validation tính trên cùng 208 WAV từ E, J, O và T.

| Trạng thái | 1 Gaussian | 2 Gaussian | 3 Gaussian |
|---:|---:|---:|---:|
| 3 | 160/208 · 76,92% | 165/208 · 79,33% | 166/208 · 79,81% |
| 4 | 167/208 · 80,29% | 172/208 · 82,69% | 172/208 · 82,69% |
| 5 | 163/208 · 78,37% | 171/208 · 82,21% | **175/208 · 84,13%** |

Cấu hình GMM-HMM cơ sở dùng 5 trạng thái và 3 Gaussian mỗi trạng thái. Bảng này mô tả validation của mô hình cơ sở.

| Nơi lưu | Nội dung |
|---|---|
| `ket_qua/model_selection.csv` và `model_selection.png` | Kết quả validation của 9 cấu hình. |
| `ket_qua/validation/` | Dự đoán từng tệp, accuracy, ma trận nhầm lẫn 52 × 52 và Viterbi của 5 mẫu validation. |
| `ket_qua/em_history.csv` và các hình `em_01_13.png` đến `em_40_52.png` | Log-likelihood tại từng vòng EM của 52 mô hình sau khi huấn luyện lại. |
| `ket_qua/em_states.png` | Vị trí, phương sai chiếu trên hai chiều và trọng số thành phần Gaussian ở các mốc EM của một trạng thái minh họa. |
| `ket_qua/mfcc_2d.png` | Sáu từ minh họa trên hai chiều MFCC gốc sau chuẩn hóa. Mỗi điểm là trung bình theo thời gian của một WAV. |
| `ket_qua/model.joblib` và `run.json` | Mô hình đã huấn luyện lại, bộ chuẩn hóa, cấu hình được chọn và thông tin các tập. |
| `ket_qua/test/` | Dự đoán, accuracy, ma trận nhầm lẫn và chuỗi Viterbi của 5 mẫu test ngẫu nhiên với seed 42. Xuất khi chạy lệnh test. |

## Kiểm thử ngoài nguồn

Hai phép thử dưới đây dùng mô hình cuối đã lưu và giữ nguyên 52 nhãn dự đoán. Chỉ chọn các bản ghi theo nhãn nguồn trùng với bảng nhãn BT4, trước khi chạy suy luận. Kết quả mô tả hai tập con công khai. Tập kiểm thử chính thức của học phần được GV phát riêng.

| Tập con | Dữ liệu được chấm | Đúng |
|---|---|---:|
| [MSWC tiếng Việt](https://mlcommons.org/datasets/multilingual-spoken-words/) | 46 clip mang cờ hợp lệ, thuộc 5 nhãn: Không, Một, Lại, Giờ, Ngày. Đây là từ cắt từ các câu đọc Common Voice bằng căn chỉnh tự động. | 0/46 (0,00%) |
| [Lingua Libre tiếng Việt](https://commons.wikimedia.org/wiki/Category:Lingua_Libre_pronunciation-vie) | 6 bản ghi phát âm rời rạc thuộc 4 nhãn: Về, Kế, Trước, Lại. | 4/6 (66,67%) |

Trên MSWC, mô hình trả về “Giúp” ở 38/46 clip. Hai lỗi Lingua Libre đều là “Về” bị nhận dạng thành “Hủy”. Số mẫu và độ phủ nhãn giới hạn, nên chỉ dùng để mô tả khả năng nhận dạng trên các nguồn này. Danh sách nguồn đến từng clip được lưu cùng kết quả.

```powershell
.\.venv\Scripts\python.exe main.py test --data data/test_mswc --output ket_qua/test_mswc
.\.venv\Scripts\python.exe main.py test --data data/test_lingua_subset --output ket_qua/test_lingua_libre
```

## Bản xử lý dành cho khác biệt nguồn thu

`robust` giữ nguyên 39 hệ số và 52 mô hình HMM. Trước khi tính delta, bước này lọc các khung có RMS thấp hơn khoảng 30 dB so với khung mạnh nhất. Hệ số MFCC[0] được trừ trung vị theo bản ghi để giảm phụ thuộc vào mức thu tuyệt đối. Mỗi WAV train có thêm một biến thể với cắt biên nhẹ, thay đổi tốc độ, giới hạn băng thông và nhiễu nhẹ. Các WAV validation và test không được tăng cường. Mốc thời gian Viterbi dùng vị trí khung trước khi lọc.

Lệnh dưới đây giữ cấu hình 5 trạng thái và 3 Gaussian của mô hình gốc để đối chiếu. Dữ liệu MSWC và Lingua Libre chỉ dùng cho suy luận. Mô hình gốc và kết quả gốc vẫn ở `ket_qua`. Bản ghi mới lưu ở `ket_qua/robust` để có thể chạy lại cả hai bản.

```powershell
.\.venv\Scripts\python.exe main.py train --frontend robust --states 5 --mixtures 3 --output ket_qua/robust
.\.venv\Scripts\python.exe main.py test --model ket_qua/robust/model.joblib --data data/test_mswc --output ket_qua/robust/test_mswc
.\.venv\Scripts\python.exe main.py test --model ket_qua/robust/model.joblib --data data/test_lingua_subset --output ket_qua/robust/test_lingua_libre
```

| Tập đánh giá | Baseline | Robust | Thích nghi MSWC |
|---|---:|---:|---:|
| Validation BT4, giữ riêng E, J, O, T | 175/208 · 84,13% | **186/208 · 89,42%** | |
| MSWC, 46 WAV · 5 nhãn có mẫu | 0/46 | 0/46 | **19/46 · 41,30%** |
| Lingua Libre, 6 WAV · 4 nhãn có mẫu | **4/6 · 66,67%** | 3/6 · 50,00% | |

## Thích nghi bằng mẫu có nhãn từ nguồn mới

Khi có bản ghi có nhãn đại diện cho nguồn mới, lệnh `adapt` học thêm một HMM 3 trạng thái và 1 Gaussian cho mỗi nhãn có đủ ít nhất hai bản ghi. Giữ 52 mô hình gốc. Với mỗi nhãn có mô hình bổ sung, chọn log-likelihood cao hơn giữa mô hình gốc và mô hình bổ sung. Việc chuẩn hóa tiếp tục dùng bộ chuẩn hóa của mô hình gốc.

```powershell
.\.venv\Scripts\python.exe main.py adapt --model ket_qua/robust/model.joblib --data data/test_mswc --output ket_qua/adapt_mswc
```

`ket_qua/adapt_mswc/predictions.csv` và `speaker_folds.csv` ghi kết quả giữ riêng từng nhóm người nói. Trong mỗi lượt, chỉ học từ các nhóm MSWC còn lại rồi dự đoán nhóm bị giữ riêng. Mô hình `adapt_mswc/model.joblib` sau đó được huấn luyện lại phần bổ sung trên cả 46 WAV và dành cho các bản ghi mới cùng nguồn. Lệnh `test` kiểm tra mã người nói trùng với dữ liệu của cả mô hình gốc và mô hình bổ sung. Kết quả 19/46 là đánh giá nội bộ có thích nghi trên nguồn MSWC, với 5 nhãn có audio để học thêm.

## Kiểm thử nội bộ từ gói dữ liệu BT4

Có thể dùng 16 người để huấn luyện (832 WAV) và 4 người để chấm (208 WAV). Một người có đủ 52 nhãn, nên mỗi nhãn có 16 bản ghi train và 4 bản ghi test. Lần chạy này giữ riêng D, I, N, S theo vị trí cách đều trong danh sách A–T và tách khỏi nhóm validation E, J, O, T đã dùng trước đó.

```powershell
.\.venv\Scripts\python.exe main.py holdout --speakers D I N S
```

Lệnh huấn luyện lại từ đầu với cấu hình đã chốt (robust, 5 trạng thái, 3 Gaussian), chỉ chuẩn hóa và tăng cường từ phần train rồi chấm phần test một lần. Các kết quả được ghi vào `ket_qua/holdout_noi_bo`, gồm `split.csv`, dự đoán, accuracy, ma trận nhầm lẫn và 5 đường Viterbi. Đây là phép thử nội bộ trên cùng nguồn thu của học phần, dùng để đối chiếu khả năng tổng quát sang người nói khác trong gói dữ liệu. Mô hình cuối đã huấn luyện bằng cả 20 người vẫn dành cho tập test chính thức.

Kết quả của lần chia này là **128/208 (61,54%)**. Theo người nói, D đúng 51/52, I đúng 11/52, N đúng 32/52 và S đúng 34/52.

## Kết hợp điểm GMM-HMM và SVM

GMM-HMM dùng chuỗi MFCC theo từng khung để tính log-likelihood cho 52 từ. SVM RBF học từ một vector 195 chiều cho mỗi WAV: trung bình và độ lệch chuẩn của 39 đặc trưng trên cả từ, cùng trung bình của 39 đặc trưng ở từng phần ba theo thời gian. Bước này cho phép SVM học ranh giới trực tiếp giữa các từ dựa trên đặc trưng phổ và diễn biến thô theo thời gian. Chương trình chuẩn hóa hai dãy điểm riêng trên 52 nhãn của từng WAV rồi tính điểm kết hợp `(1 − w) × điểm HMM + w × điểm SVM`.

1. Dùng 12 người (624 WAV) để học bộ chuẩn hóa, GMM-HMM và SVM. Chỉ tăng cường WAV của nhóm đang huấn luyện.
2. Dùng E, J, O, T (208 WAV) để chọn 3–5 trạng thái, 1–3 Gaussian mỗi trạng thái và trọng số SVM trong `0 / 0,15 / 0,30 / 0,45 / 0,60`. Khi bằng điểm, ưu tiên trọng số SVM nhỏ hơn, sau đó ít trạng thái và ít Gaussian hơn.
3. Ghi cấu hình đã chọn ra `selection.json` rồi huấn luyện lại trên cả 16 người phát triển (832 WAV). Chấm D, I, N, S (208 WAV) và đối chiếu với GMM-HMM 5 trạng thái, 3 Gaussian trên cùng dữ liệu và cùng bước chuẩn hóa. Chương trình kiểm tra trùng tín hiệu WAV giải mã giữa các nhóm.

```powershell
.\.venv\Scripts\python.exe main.py fusion-study
```

Thư mục `ket_qua/fusion_study` lưu điểm validation của mọi cấu hình trong `validation_grid.csv`, dự đoán đối chiếu theo từng WAV trong `holdout_comparison.csv` và mô hình thực nghiệm trong `model_16_speakers.joblib`. Có thể dùng mô hình này với lệnh `test --model ket_qua/fusion_study/model_16_speakers.joblib --data <thu_muc_test_moi>`. Trường `log_likelihood` trong `holdout/predictions.csv` là điểm GMM-HMM của từ được chọn. Bộ D, I, N, S đã được chấm trong thí nghiệm trước, nên đây là kết quả đối chiếu nội bộ. Bộ test chính thức của GV chưa được dùng.

Validation chọn **3 trạng thái, 2 Gaussian mỗi trạng thái và trọng số SVM 0,60**, đúng **183/208 (87,98%)**. GMM-HMM tốt nhất trên cùng lượt validation cũng có 3 trạng thái, 2 Gaussian và đúng **175/208 (84,13%)**.

| Người nói giữ riêng | GMM-HMM 5 trạng thái, 3 Gaussian | GMM-HMM + SVM đã chọn |
|---|---:|---:|
| D | 51/52 | 50/52 |
| I | 11/52 | 12/52 |
| N | 32/52 | 40/52 |
| S | 34/52 | 38/52 |
| Tổng | 128/208 (61,54%) | **140/208 (67,31%)** |

Mô hình kết hợp sửa đúng 22 bản ghi mà GMM-HMM đối chứng nhận dạng sai và nhận dạng sai 10 bản ghi mà đối chứng trả lời đúng. Mức tăng ròng là 12 bản ghi, tương đương 5,77 điểm phần trăm. Người nói I vẫn khó nhận dạng với 12/52 bản ghi đúng. Lần chạy không phát hiện WAV có tín hiệu giải mã giống hệt giữa các nhóm.

## Mở rộng bằng DTW và SVM theo quỹ đạo

Luồng BT4 tiếp tục dùng chuỗi MFCC 39 chiều, 52 mô hình GMM-HMM hiệp phương sai đường chéo và điểm Forward. Cấu hình HMM 3 trạng thái, 2 Gaussian lấy từ lượt chọn cấu hình bằng nhóm phát triển ở phần trên. GMM-HMM tham gia chấm điểm cho mọi cấu hình mở rộng. Chương trình vẫn xuất nhãn từng WAV, ma trận nhầm lẫn và chuỗi trạng thái Viterbi của 5 mẫu.

- **SVM theo quỹ đạo** dùng MFCC và delta ở 6 vùng theo thời gian. Vector này giữ thứ tự các phần của từ. SVM cũ dùng trung bình, độ lệch chuẩn toàn từ và trung bình ở 3 vùng.
- **DTW** so sánh từ mới với WAV mẫu của từng nhãn. Mỗi quỹ đạo có 24 mốc, đường căn chỉnh được giới hạn lệch tối đa 5 mốc và điểm mỗi nhãn lấy từ 3 mẫu gần nhất. Vòng lặp quy hoạch động chạy bằng Numba. [Sakoe và Chiba, 1978](https://jeffe.web.engr.illinois.edu/teaching/compgeom/refs/Sakoe-Chiba-DTW.pdf)
- **DTW có cao độ** thử thêm log-F0 tương đối so với trung vị của từng WAV. Chi phí cao độ chỉ được cộng ở cặp khung có thanh tính ở cả hai bản ghi. Cao độ được thử ở nhánh phụ để kiểm tra giá trị của đường nét thanh điệu. [Leang và cộng sự, 2025](https://arxiv.org/abs/2507.22964)

Lệnh `advanced-study` học trên 12 người, so sánh 11 cách kết hợp trên E, J, O, T và chốt cấu hình trước khi mở WAV của D, I, N, S. Khi bằng điểm, lấy cấu hình đứng trước trong bảng định trước. Sau khi chốt, chương trình học lại trên 16 người và chấm 4 người giữ riêng. Điểm đối chứng là phiên bản GMM-HMM + SVM ở phần trước, tái huấn luyện trên cùng 832 WAV. Các tệp `validation_profiles.csv`, `selection.json`, `holdout_comparison.csv` và `run.json` lưu kết quả trong `ket_qua/advanced_study`.

```powershell
.\.venv\Scripts\python.exe main.py advanced-study
.\.venv\Scripts\python.exe main.py advanced-train
.\.venv\Scripts\python.exe main.py test --model ket_qua/advanced_full/model.joblib --data "duong-dan-test-GV" --output ket_qua/advanced_full/test
```

`advanced-train` dùng cấu hình đã chốt để học trên đủ 20 người, xuất mô hình và lịch sử EM. Mô hình 20 người dành cho dữ liệu mới do GV phát. Chỉ mô hình 16 người được dùng để báo cáo điểm nội bộ của D, I, N, S.

Validation chọn tổ hợp **25% GMM-HMM, 35% SVM tổng hợp, 40% SVM theo quỹ đạo**, đạt **185/208 (88,94%)** so với 183/208 (87,98%) của đối chứng. Cấu hình có DTW tốt nhất đạt 181/208. Bản được chọn bỏ qua tính F0 và DTW khi kiểm thử.

| Người nói giữ riêng | GMM-HMM + SVM trước đó | GMM-HMM + hai SVM |
|---|---:|---:|
| D | 50/52 | 52/52 |
| I | 12/52 | 14/52 |
| N | 40/52 | 39/52 |
| S | 38/52 | 41/52 |
| Tổng | 140/208 (67,31%) | **146/208 (70,19%)** |

Mức tăng ròng là 6 từ đúng, tương đương 2,88 điểm phần trăm. D, I, N, S là tập giữ riêng đã được chấm trong các lượt trước. Chương trình dùng nhóm này để đo đối chiếu nội bộ sau khi đã chốt cấu hình và không phát hiện WAV có tín hiệu giải mã giống hệt giữa các nhóm.
