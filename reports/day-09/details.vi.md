# Ngày 9 · Tối ưu chi phí và khóa mô hình

[Tiến độ dự án](../../README.md) · [Mốc B2 và các nhóm đặc trưng](../day-08/README.md)

**Chọn LightGBM không trọng số, lần thử số 15 của phiên GPU 14.** Chi phí kiểm định theo thời gian trong Train giảm 3,80% so với B2. Trên Calibration, B2 vẫn rẻ hơn 795,68 USD. Chưa đánh giá Test.

Cả ba lượt kiểm định, các lần thử Optuna, mốc B2 và lần huấn luyện cuối đều dùng GPU. CPU phụ trách đọc và mã hóa dữ liệu, điều phối, chấm điểm và ghi báo cáo. Giữ riêng [báo cáo CPU trước khi chuyển thiết bị](https://github.com/TruongTrikhai/FraudDetection/blob/ded643d5c60887342237bf310270ad3dc332a392/reports/day-09/README.md).

## Phần 1 · Kiểm định theo thời gian trong Train

Cả bốn phương án dùng các cột gốc của B2. Ngày 8 chưa ghi nhận lợi ích khi thêm từng nhóm đặc trưng. Giữ cùng đầu vào giúp so sánh trực tiếp thuật toán và cách huấn luyện. Vì quyết định này đã tham khảo Calibration, các kết quả trên tập đó chỉ dùng để mô tả.

[Quy trình kiểm định](../../src/fraud_detection/tuning.py) sắp xếp giao dịch theo thời gian và giữ nguyên từng nhóm cùng giây. Các mốc sau là tỷ lệ dự kiến trong Train. Nếu gặp nhiều dòng cùng giây, mốc chuyển về đầu giây đó.

| Lượt | Huấn luyện từ đầu Train | Chọn ngưỡng | Đo chi phí |
| --- | --- | --- | --- |
| 1 | 0–30% | 30–40% | 40–60% |
| 2 | 0–50% | 50–60% | 60–80% |
| 3 | 0–70% | 70–80% | 80–100% |

Mỗi lượt học lại bảng mã và các ranh giới chia giá trị chỉ trên phần huấn luyện. Giá trị phân loại mới được xem như thiếu. Dùng [quy tắc Ngày 5](../../src/fraud_detection/threshold.py) để chọn ngưỡng tại khối giữa, sau đó giữ nguyên khi tính thiệt hại trên khối cuối. Giả định nhãn quá khứ của Train đã có sẵn trong thí nghiệm ngoại tuyến này.

Điểm để xếp hạng là tổng chi phí mô phỏng trên ba khối đánh giá chia cho tổng số giao dịch ở các khối đó. Ba khối không trùng nhau. Mỗi lần bỏ sót mất toàn bộ số tiền, mỗi lần chặn nhầm mất 5 USD cộng 15% số tiền. FPR chỉ là chỉ số chẩn đoán. Test dành cho Ngày 13.

Kết quả chia 413.378 dòng Train từ `make reproduce` trên Kaggle như sau.

| Lượt | Học mô hình | Chọn ngưỡng | Đánh giá |
| --- | ---: | ---: | ---: |
| 1 | 124.013 | 41.338 | 82.675 |
| 2 | 206.689 | 41.337 | 82.676 |
| 3 | 289.364 | 41.338 | 82.676 |

## Phần 2 · Tối ưu và lưu từng lần thử

[Chương trình Ngày 9](../../src/fraud_detection/day09.py) dùng Optuna TPE với hai đợt, mỗi đợt thử 10 cấu hình cho từng họ mô hình. Mốc B2 chạy riêng một lần theo cùng ba lượt thời gian. Tất cả các mô hình dùng cùng seed trong [cấu hình](../../config.yaml).

| Phương án | Tham số được thử | Trọng số huấn luyện |
| --- | --- | --- |
| B2 | LightGBM mặc định của Ngày 5 | Đồng đều |
| LightGBM | 60–140 cây, tốc độ học 0,035–0,16, 16–64 lá, 20–180 dòng tối thiểu mỗi lá, tỷ lệ cột 0,55–1 và L2 từ 0,1 đến 10 | Đồng đều |
| LightGBM theo số tiền (`amount`) | Cùng miền tìm kiếm với LightGBM, tối ưu riêng | Chính xác `TransactionAmt` của từng dòng học |
| CatBoost | 60–140 cây, tốc độ học 0,035–0,16, độ sâu 4–7 và L2 từ 1 đến 20 | Đồng đều |

Hai biến thể LightGBM tối ưu dùng tối đa 63 khoảng chia. CatBoost dùng 32 biên và cùng cách mã hóa số cho cột phân loại như B2. Đây là so sánh các cấu hình đã tối ưu riêng. Chênh lệch giữa hai biến thể LightGBM có thể đến từ cả trọng số lẫn tham số khác nhau. Mọi phương án đều dùng cùng hàm chi phí, không nhân trọng số lần nữa khi chấm điểm.

Sau bốn lần thử hoàn chỉnh trong mỗi họ, `MedianPruner` có thể dừng các cấu hình kém ở lượt đầu hoặc lượt thứ hai. Chỉ các cấu hình đã chạy đủ ba lượt mới được xét. Nếu bằng điểm thì giữ lần thử đầu tiên, sau đó ưu tiên theo thứ tự bảng. Chọn cấu hình chính và ghi `locked_params.json` trước khi nạp Calibration để đối chiếu.

Từng lần thử lưu ngưỡng và chi phí từng khối vào `study.sqlite3`. Đợt sau mở lại cùng cơ sở dữ liệu, kiểm tra cấu hình, mã băm dữ liệu, ranh giới thời gian và phiên bản thư viện. Sau khi chọn mô hình, chương trình tạo một bản ghi MLflow cho mỗi lần thử, gồm cả lần dừng sớm và mốc B2. Các cấu hình được chọn có thêm chỉ số Calibration. Tệp `mlruns.zip` chứa thư mục `mlruns/` để xem trên máy.

## Phần 3 · Xếp hạng và khóa tham số trên GPU

[Phiên 14 trên Kaggle](https://www.kaggle.com/code/poleyboo/frauddetection/edit) chạy `make reproduce` từ [commit 1573f49](https://github.com/TruongTrikhai/FraudDetection/commit/1573f498ba9dcb0a4ca571a453c34588feb221c7) ngày 15/12/2026. [GitHub Actions đã đạt](https://github.com/TruongTrikhai/FraudDetection/actions/runs/49366443243). Có 34 cấu hình chạy đủ ba khối, 26 cấu hình dừng sớm và một mốc B2. Đã đối chiếu toàn bộ 61 bản ghi MLflow với SQLite, gồm thiết bị huấn luyện, trạng thái và điểm kiểm định. Số thứ tự lần thử bắt đầu từ 0 trong từng study.

| Mô hình | Chạy đủ | Dừng sớm | Lần chọn | Chi phí trên 248.027 dòng đánh giá (USD) | USD/giao dịch |
| --- | ---: | ---: | ---: | ---: | ---: |
| B2 | 1 | 0 | Cố định | 1.004.212,60 | 4,048804 |
| **LightGBM** | **13** | **7** | **15** | **966.049,38** | **3,894936** |
| LightGBM theo số tiền | 13 | 7 | 16 | 974.594,01 | 3,929387 |
| CatBoost | 8 | 12 | 18 | 1.065.039,87 | 4,294048 |

LightGBM thường dẫn đầu ở khối thứ nhất và thứ ba. Ở khối thứ hai, B2 có chi phí thấp nhất. Khi gộp cả ba khối theo số giao dịch, LightGBM thường giảm 3,80% so với B2. Điểm này có thể lạc quan vì cũng được dùng để tìm tham số.

Tham số đã khóa của `lightgbm` dùng 432 cột gốc, LightGBM 4.7.0 và không gán trọng số theo số tiền. Trình huấn luyện truyền `iterations` làm `num_boost_round`.

```json
{
  "iterations": 120,
  "learning_rate": 0.07685027420828833,
  "num_leaves": 56,
  "min_data_in_leaf": 40,
  "feature_fraction": 0.6923003434549716,
  "lambda_l2": 0.8617815174021957,
  "objective": "binary",
  "seed": 42,
  "num_threads": 4,
  "verbosity": -1,
  "force_col_wise": true,
  "max_bin": 63,
  "feature_pre_filter": false,
  "device_type": "gpu",
  "gpu_platform_id": 0,
  "gpu_device_id": 0
}
```

## Phần 4 · Đối chiếu trên Calibration

Cả bốn phương án được huấn luyện lại trên toàn bộ Train. Mỗi phương án chọn một ngưỡng riêng trên 59.054 giao dịch Calibration, gồm 2.061 ca gian lận. Ngưỡng trong bảng được làm tròn. Recall tại FPR không quá 1% dùng một điểm khác trên đường ROC. Tỷ lệ chặn nhầm thực tế của LightGBM ở ngưỡng tối ưu chi phí là 3,57%.

| Mô hình | PR-AUC | Brier | Recall khi FPR ≤ 1% | Ngưỡng | Chặn nhầm | Bỏ sót | Thiệt hại (USD) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B2 | 0,605536 | 0,020144 | 52,55% | 0,12451024 | 1.431 | 779 | **181.326,81** |
| LightGBM | **0,623129** | **0,019589** | **54,20%** | 0,09126032 | 2.032 | 667 | 182.122,48 |
| LightGBM theo số tiền | 0,557052 | 0,021498 | 48,37% | 0,10814820 | 1.829 | 805 | 182.545,53 |
| CatBoost | 0,556802 | 0,021596 | 48,76% | 0,10629386 | 1.637 | 860 | 201.537,47 |

**B2 có chi phí thấp nhất trên Calibration.** LightGBM giảm 112 ca bỏ sót, tiết kiệm 21.258,57 USD, nhưng chặn nhầm thêm 601 giao dịch và phát sinh thêm 22.054,24 USD. Tính trên số chưa làm tròn, chi phí cao hơn B2 795,68 USD (0,44%). Ngưỡng được chọn và đo trên cùng Calibration nên chưa thể suy ra kết quả trên Test.

Theo tiêu chí đã định trước, giữ LightGBM lần 15 để hiệu chỉnh xác suất ở Ngày 10 và tiếp tục giữ B2 làm mốc. Dùng cột `lightgbm` trong `calibration_predictions.parquet` của phiên 14. Đã nạp lại bốn mô hình, đối chiếu 236.216 xác suất và quyết định, cộng lại chi phí theo từng giao dịch và kiểm tra điểm cắt có chi phí thấp nhất cho từng phương án.

## Phần 5 · Chuyển sang GPU

Phiên CPU số 12 trên Kaggle đã nhận lệnh hủy. Phiên GPU dùng study mới và tự xếp hạng lại. [LightGBM](https://pypi.org/project/lightgbm/4.7.0/) dùng OpenCL của NVIDIA với `device_type=gpu`. [CatBoost](https://catboost.ai/docs/en/features/training-on-gpu) dùng `task_type=GPU`. Không tự chạy lại trên CPU nếu thiếu GPU. Tham số và kết quả có thể khác giữa các thiết bị, kể cả khi cùng seed.

Trong Output, `gpu.txt` ghi tên thiết bị và phiên bản driver. `training_gpu.csv` ghi tỷ lệ sử dụng GPU và bộ nhớ mỗi hai giây. Kiểm tra thêm `contract.train_device`, tham số từng mô hình và tên `winner` trong `locked_params.json`. Khi nạp để kiểm tra trên máy, chương trình lấy cấu hình gốc từ tệp khóa và không huấn luyện lại.

**Kiểm tra CatBoost.** Trong lần chạy GPU đầu tiên (phiên 13), CatBoost chỉ phân biệt ba mức xác suất trên 59.054 dòng Calibration. Cả 60 cây đều có hai hoặc bốn lá. Bản này chỉ dùng để chẩn đoán. Từ `search_version=2`, CatBoost nhận trực tiếp ma trận đầu vào của khối huấn luyện để tự chia khoảng. Nhật ký ghi số mức xác suất và số lá tối đa của từng lượt. Chương trình từ chối tiếp tục study GPU cũ với cách xử lý mới.

Bản sửa ở phiên 14 cho **57.905 mức xác suất** trên cùng Calibration. Cả 140 cây trong mô hình CatBoost cuối đều có 128 lá. Kaggle cấp hai Tesla T4, các mô hình dùng GPU số 0. Trong khoảng 12 phút ghi nhận bởi `nvidia-smi`, GPU này có lúc đạt 100% và dùng tới 14.175 MiB. Giữ lại đúng bộ đầu ra của phiên 14 vì ngay cả B2 cũng có thể thay đổi điểm số giữa các lần huấn luyện trên GPU.

## Tái lập và kiểm tra

Dùng [notebook Ngày 9](../../notebooks/08_tuning.ipynb) theo [hướng dẫn Kaggle](../../notebooks/README.md). Trên máy, dùng Parquet Ngày 1 đã kiểm tra mã băm hoặc hai CSV huấn luyện trong `data/raw/`. Các lệnh sau chạy ở thư mục gốc. Trên Windows có MinGW, thay `make` bằng `mingw32-make`.

| Mục đích | Lệnh |
| --- | --- |
| Chạy cả hai đợt ở thư mục mới | `uv run --locked make reproduce-day09 REPORT_DIR=artifacts/day-09-new` |
| Chạy đợt đầu ở thư mục mới | `uv run --locked make reproduce-day09 BATCHES=1 REPORT_DIR=artifacts/day-09-resume` |
| Tiếp tục đến hết đợt hai | `uv run --locked make reproduce-day09 BATCHES=2 REPORT_DIR=artifacts/day-09-resume` |
| Kiểm tra đầu ra mặc định | `uv run --locked python -X utf8 -m fraud_detection.day09 --verify-only --report-dir artifacts/day-09-gpu` |
| Chạy kiểm thử riêng | `uv run --locked pytest -q tests/test_tuning.py` |

Mỗi thư mục dành cho một tiến trình ghi. Nếu đã đủ số lần thử, lệnh chạy lại dùng các kết quả SQLite rồi huấn luyện lại bốn mô hình cuối. Dùng thư mục mới nếu muốn tìm kiếm lại từ đầu. Để kiểm tra Output đã tải từ Kaggle, thêm `--report-dir` trỏ tới thư mục đó. Nếu chỉ chạy đợt đầu, truyền thêm `--batches 1` khi kiểm tra.

| Tệp riêng tư trong Output | Cách sử dụng |
| --- | --- |
| `README.md`, `metrics.json`, `tuning.png` | Đọc bảng so sánh, ngưỡng đầy đủ, ma trận nhầm lẫn và mã băm. Biểu đồ do notebook vẽ. |
| `locked_params.json`, `encoder.json` | Xem họ mô hình đã chọn, tham số, cách dùng trọng số, thứ tự cột và bảng mã Train. |
| `study.sqlite3`, `mlruns.zip` | Xem lần thử bằng Optuna hoặc giải nén để đọc bằng MLflow với đường dẫn cục bộ đến `mlruns/`. |
| `models/*.txt`, `models/catboost.cbm` | Nạp lại mô hình bằng thư viện gốc. |
| `calibration_predictions.parquet` | Lấy cột có tên trùng trường `winner` cho bước hiệu chỉnh xác suất Ngày 10. |

[Kiểm thử](../../tests/test_tuning.py) dùng dữ liệu giả, bao gồm nhãn và số tiền cố ý không hợp lệ trong Test. Các phép kiểm tra bao phủ thứ tự thời gian, từ điển học riêng theo khối, trọng số, chọn ngưỡng, loại lần dừng sớm, tiếp tục SQLite, ghi MLflow, nạp lại mô hình và phát hiện thay đổi tệp khóa.
