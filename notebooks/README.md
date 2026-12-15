# Chạy riêng trên Kaggle

Các notebook lấy mã từ [TruongTrikhai/FraudDetection](https://github.com/TruongTrikhai/FraudDetection) và tạo môi trường riêng theo `uv.lock`. Các ngày 1–9 có thể chạy với hai CSV huấn luyện. Các ngày 10–12 cần điểm của mô hình đã khóa từ phiên 14.

## Chuẩn bị

1. Đăng nhập và truy cập [IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection/data). Xem và chấp nhận điều khoản cuộc thi nếu bạn đồng ý.
2. Mở notebook riêng tư của dự án. Nếu chạy lần đầu trên tài khoản khác, nhập tệp của ngày cần chạy. Bật Internet rồi thêm dữ liệu cuộc thi bằng **Add Data**.
3. Kiểm tra biến `INPUT` ở ô mã đầu tiên. Thư mục này phải chứa trực tiếp `train_transaction.csv` và `train_identity.csv`. Nếu đường dẫn tự nhận khác với thư mục hiển thị trong Kaggle, sửa `INPUT` theo đường dẫn thật.

## Ngày 13 · Đánh giá cuối và dựng lại báo cáo

[12_final_evaluation.ipynb](12_final_evaluation.ipynb) kiểm tra GitHub trước khi làm việc với dữ liệu. Sau khi [bảng tổng hợp](../reports/day-13/metrics.json) được công bố, notebook chọn commit đầu tiên chứa bảng này và gọi `make reproduce` để dựng lại báo cáo và biểu đồ. Chế độ này không cần dữ liệu giao dịch, không huấn luyện và không mở Test.

Lần chạy gốc dùng T4, hai CSV huấn luyện và nguồn riêng tư chứa hai mô hình LightGBM của phiên 14, Platt phiên 16 cùng bản thay đổi mã Ngày 13 đã khóa bằng SHA-256. Notebook áp dụng bản thay đổi vào commit Ngày 12 trước khi chạy kiểm thử bằng dữ liệu giả lập. Bản thay đổi chỉ chứa mã chạy và kiểm thử. Cách này giữ mã đánh giá cố định trước khi có kết quả và cho phép đưa mã cùng báo cáo vào một commit.

Khi kiểm tra Output gốc, giữ nguyên cả thư mục đã tải về. Chạy `uv run --locked python -X utf8 -m app.day13 --verify-only --report-dir <thư_mục_kết_quả>` để đối chiếu mã băm với [báo cáo Ngày 13](../reports/day-13/README.md). Giữ riêng mô hình, bộ mã hóa và hai bảng `actions.parquet`, `decisions.parquet`.

## Ngày 12 · Xác thực bổ sung và độ nhạy

Chọn [11_sensitivity.ipynb](11_sensitivity.ipynb), bật **GPU T4** và Internet. Giữ notebook riêng tư. Dùng nguồn của phiên 18 gồm dữ liệu cuộc thi và `lightgbm-v14.npy` từ nguồn điểm riêng tư. Cũng có thể dùng trực tiếp hai tệp Output phiên 14 theo hướng dẫn Ngày 10 nếu Kaggle hỗ trợ gắn đúng phiên bản.

Chọn **Save Version → Save & Run All**. Lệnh `make reproduce` tại commit `1e55f4c` của phiên 19 tái lập Platt bằng GPU, chạy cả 27 kịch bản trên Calibration và ghi [bảng độ nhạy](../reports/sensitivity.md). Trên nhánh hiện tại dùng `make reproduce-day12`. Kiểm tra [README Ngày 12](../reports/day-12/README.md). Tải và giữ riêng `decisions.parquet`, `metrics.json`, `sensitivity.csv`, báo cáo, biểu đồ và các tệp môi trường. Kiểm tra bằng `uv run --locked python -X utf8 -m app.day12 --verify-only --day09-dir <thư_mục_phiên_14> --report-dir <thư_mục_kết_quả>`.

## Ngày 11 · Ngưỡng chặn theo số tiền

Chọn [10_decision_engine.ipynb](10_decision_engine.ipynb), bật **GPU T4** và Internet. Dùng nguồn điểm riêng tư và dữ liệu cuộc thi như Ngày 12. Chọn **Save Version → Save & Run All**. Notebook gọi `make reproduce` tại commit `342ace2` của phiên 18, học lại ba lượt Platt bằng OpenCL trên GPU và đối chiếu dãy xác suất với mã băm của phiên 16. Trên nhánh hiện tại dùng `make reproduce-day11`.

Kiểm tra [báo cáo Ngày 11](../reports/day-11/README.md). Tải riêng `decisions.parquet`, `metrics.json`, `decisions.png`, `README.md` cùng các tệp môi trường và nhật ký GPU. Để kiểm tra lại trên máy, dùng `uv run --locked python -X utf8 -m app.day11 --verify-only --day09-dir <thư_mục_phiên_14> --report-dir <thư_mục_kết_quả>`.

## Ngày 10 · Hiệu chỉnh xác suất theo thời gian

Chọn [09_calibration.ipynb](09_calibration.ipynb), bật **GPU T4** và Internet. Thêm Output phiên 14 của notebook riêng tư gồm `locked_params.json` và `calibration_predictions.parquet`. Nếu không thể gắn phiên trước của cùng notebook, dùng một nguồn riêng tư chứa `lightgbm-v14.npy` cùng dữ liệu cuộc thi. Tệp này chỉ gồm mảng float64 một chiều của cột `lightgbm` theo đúng thứ tự gốc. Chương trình kiểm tra mã băm của điểm và các dòng Calibration trong cả hai cách.

Chạy **Save Version → Save & Run All**. Notebook gọi `make reproduce` tại commit `cb9184b` của phiên 16 rồi nạp lại từng bộ tham số để kiểm tra. Trên nhánh hiện tại dùng `make reproduce-day10`. Xem [báo cáo Ngày 10](../reports/day-10/README.md). Tải và giữ riêng `calibrator.json`, `calibration_oof.parquet`, `metrics.json`, `reliability.png`, `README.md` và thông tin môi trường.

## Ngày 9 · Optuna và chọn mô hình

Chọn [08_tuning.ipynb](08_tuning.ipynb), bật **Accelerator → GPU T4** và **Save Version → Save & Run All**. Bản mẫu đã cố định theo commit của phiên GPU 14. Trên nhánh hiện tại dùng `make reproduce-day09 REPORT_DIR=artifacts/day-09-new`. Giữ riêng study GPU và CPU. Xem `gpu.txt` và `training_gpu.csv` để kiểm tra thiết bị và mức sử dụng GPU.

Notebook gọi `make reproduce` cho hai đợt Optuna, mỗi đợt 30 lần thử. Mốc B2 chạy riêng. Đợt hai mở lại `study.sqlite3` của đợt một. Nếu chạy tiếp trong phiên khác, chép tệp SQLite đã lưu từ cùng cấu hình vào thư mục `WORK` trước ô huấn luyện. Lệnh `python -m fraud_detection.day09 --verify-only` kiểm tra mô hình, bảng xếp hạng và các quyết định trên Calibration.

Đọc [báo cáo từng phần](../reports/day-09/README.md), `README.md` và `tuning.png`. Giữ riêng toàn bộ Output, gồm cả `locked_params.json`, `study.sqlite3`, `mlruns.zip`, `models/`, `encoder.json`, `calibration_predictions.parquet`, `metrics.json`, `commit.txt`, `requirements.lock` và `config.yaml`.

## Ngày 8 · Kiểm tra rò rỉ và đóng góp của từng nhóm

Chọn [07_ablation.ipynb](07_ablation.ipynb), dùng CPU rồi **Save Version → Save & Run All**. Bản mẫu đã cố định theo [commit Ngày 8](https://github.com/TruongTrikhai/FraudDetection/commit/b7abc7edc144dbc52f031f5af8ba1e8aa991a294).

Notebook gọi `make reproduce` để kiểm tra 58 cột lịch sử, huấn luyện B2 và ba cấu hình thêm từng nhóm đặc trưng. Lệnh `python -m fraud_detection.day08 --verify-only` nạp lại các mô hình, kiểm tra xác suất, quyết định và chỉ số. Đọc [báo cáo từng phần](../reports/day-08/README.md) và hai tệp `README.md`, `ablation.png` trong Output.

Giữ riêng `models/`, `design.json`, `metrics.json` và `calibration_predictions.parquet`. Khi tải về, giữ nguyên cấu trúc thư mục cùng `commit.txt`, `requirements.lock` và `config.yaml`.

## Ngày 7 · Mức chênh lệch và bối cảnh

Chọn [06_deviation_context.ipynb](06_deviation_context.ipynb), dùng CPU rồi **Save Version → Save & Run All**. Bản mẫu đã cố định mã nguồn ở `1f32758`. Trên nhánh hiện tại dùng `make reproduce-day07`.

Notebook gọi `make reproduce` để tạo bảng gồm 58 đặc trưng và hai khóa ghép. Lệnh `src/features_offline.py --behavior --verify-only` kiểm tra lại từng cột. Xem [danh mục và cách tính](../reports/day-07/README.md), `README.md` và `behavior_coverage.png` trong Output.

Giữ riêng `data/interim/features.parquet`, tệp `.sha256` đi kèm và `features.json` chứa thứ tự cột từng nhóm. Lưu cả `commit.txt`, `config.yaml` và `requirements.lock` để tái lập. Trước khi ghép theo `TransactionDT` và `TransactionID`, đối chiếu mã băm và kiểm tra mỗi giao dịch xuất hiện đúng một lần.

## Ngày 6 · Lịch sử theo UID và DeviceInfo

Chọn [05_velocity.ipynb](05_velocity.ipynb), dùng CPU rồi **Save Version → Save & Run All**. Bản mẫu đã cố định mã nguồn ở `d603a23`. Trên nhánh hiện tại dùng `make reproduce-day06`.

Notebook gọi `make reproduce` để tạo bảng lịch sử cho toàn bộ giao dịch. Lệnh `src/features_offline.py --verify-only` tính lại từng cột và kiểm tra dữ liệu đã lưu. Xem [quy tắc tính](../reports/day-06/README.md), `README.md` và biểu đồ `velocity_coverage.png` trong Output. Thống kê độ phủ chỉ dùng Train và Calibration.

Giữ riêng `data/interim/velocity.parquet` cùng `.sha256`, `velocity.json`, `config.yaml`, `commit.txt` và `requirements.lock`. Đối chiếu mã băm và ghép một dòng với một dòng theo cả `TransactionDT` và `TransactionID`.

## Ngày 5 · Ngưỡng B2 và block bootstrap

Chọn [04_threshold_bootstrap.ipynb](04_threshold_bootstrap.ipynb), dùng CPU rồi **Save Version → Save & Run All**. Bản mẫu đã cố định mã nguồn ở `f1c0d37`. Trên nhánh hiện tại dùng `make reproduce-day05`.

Notebook gọi `make reproduce` để huấn luyện lại trên Train, chọn ngưỡng cố định của B2 trên Calibration và tính khoảng tin cậy bằng các khối 24 giờ. Lệnh `--verify-only` kiểm tra lại ngưỡng, toàn bộ đường chi phí và từng lần lấy mẫu. Xem [cách đọc kết quả](../reports/day-05/README.md).

Trong Output, mở `README.md` và `threshold_bootstrap.png`. Giữ `policy.json` cùng `day-04/B1.txt` và `day-04/features.json` để áp dụng đúng mô hình, bảng mã và ngưỡng. Khi tải về, giữ cấu trúc thư mục `day-04/` và lưu riêng cả `metrics.json`, `bootstrap.parquet` và `threshold_curve.parquet`. Chưa dùng Test để đo hiệu quả.

## Ngày 4 · Đánh giá B0 và B1

Chọn [03_baselines.ipynb](03_baselines.ipynb), dùng CPU rồi **Save Version → Save & Run All**. Bản mẫu đã cố định mã nguồn ở `d5441bc`. Trên nhánh hiện tại dùng `make reproduce-day04`.

Notebook gọi `make reproduce`, huấn luyện XGBoost và LightGBM trên Train, sau đó dùng `src/evaluate.py` để kiểm tra lại kết quả trên Calibration. Xem [cách đọc các chỉ số](../reports/day-04/README.md) và hai tệp `README.md`, `baselines.png` trong Output. Các điểm tròn trên đường precision–recall thể hiện ngưỡng chặn 0,5.

Giữ riêng `B0.ubj`, `B1.txt`, `features.json`, `calibration_predictions.parquet` và thư mục dữ liệu. Khi tải về, giữ cùng `metrics.json`, `commit.txt`, `requirements.lock` và `config.yaml` để có thể kiểm tra kết quả. Tập Test chưa được dùng để dự đoán hoặc đánh giá.

## Ngày 3 · Tạo UID và đo tính nhất quán

Chọn [02_uid_quality.ipynb](02_uid_quality.ipynb), sau đó **Save Version → Save & Run All**. Notebook gọi `make reproduce` tại commit `caa204a` để xác minh bảng gốc, tạo lại hoặc kiểm tra phân tập và tạo UID từng dòng. Trên nhánh hiện tại dùng `make reproduce-day03`.

Trong Output, xem `README.md`, `uid_quality.json` và biểu đồ `uid_quality.png`. Tệp `data/interim/uid_index.parquet` chỉ chứa ID giao dịch, thời điểm và UID. Giữ toàn bộ tệp này riêng tư. Dùng `.sha256` đi kèm để kiểm tra bản tải về trước khi ghép với dữ liệu Ngày 2.

## Ngày 2 · Chia theo thời gian và xem EDA

Mở [01_eda_oot_split.ipynb](01_eda_oot_split.ipynb) và chọn **Save Version → Save & Run All**. Khi chưa có Parquet trong phiên mới, `make reproduce` ghép dữ liệu từ hai CSV và đối chiếu SHA-256 với Ngày 1. Khi đã có tệp khớp mã băm, chương trình dùng lại tệp đó.

Kiểm tra bảng số lượng, thời gian giả lập, tỷ lệ gian lận và mức thay đổi phân bố trong `README.md` của Output. Biểu đồ `drift.png` so sánh tỷ lệ gian lận và tỷ lệ thiếu thông tin thiết bị.

- `data/interim/split_index.parquet` ghi tập của mỗi giao dịch theo thứ tự thời gian. Tệp `.sha256` đi kèm dùng để kiểm tra bản tải về.
- `eda.json` lưu thống kê trước khi làm tròn và mã băm của cả hai tệp Parquet.
- `commit.txt`, `requirements.lock` và `config.yaml` ghi nhận mã nguồn, môi trường và cấu hình. Notebook Ngày 2 đã cố định mã nguồn ở `ea29574`. Trên nhánh hiện tại dùng `make reproduce-day02` để tạo lại báo cáo này.

Giữ Output riêng tư. Khi đối chiếu với máy cá nhân, đặt kết quả tải về ở thư mục riêng trong `artifacts/` và so sánh mã băm trước khi sử dụng.

## Ngày 1 · Chạy riêng bước ghép bảng

Giữ `VERIFY = True` và chọn **Save Version → Save & Run All**. Notebook ghi lại mã commit đã dùng, tạo Parquet và chạy lại trong tiến trình mới. Nếu hai mã SHA-256 trùng nhau, notebook in thông báo xác nhận và lưu báo cáo. Khi gặp lỗi mã băm, giữ lại log và kiểm tra phiên bản mã cùng dữ liệu đầu vào trước khi chạy tiếp.

| Tệp trong `/kaggle/working/` | Công dụng |
| --- | --- |
| `README.md` | Báo cáo lần chạy, phiên bản Python, mã nguồn và SHA-256 |
| `data/interim/merged.parquet` | Bảng đầu vào cho bước chia dữ liệu theo thời gian |
| `data/interim/merged.parquet.sha256` | Kiểm tra tệp khi tải xuống hoặc so sánh giữa các phiên |
| `commit.txt` | Mã Git chính xác của lần chạy |
| `requirements.lock` | Phiên bản thư viện trong môi trường xử lý |
| `config.yaml` | Cấu hình đi kèm đầu ra |

Biến `REVISION` đã được đặt theo [commit xử lý dữ liệu Ngày 1](https://github.com/TruongTrikhai/FraudDetection/commit/6a5e142b59f44b6086eaf3f719a923ad920a9cdb). Để tái lập một lần chạy khác, dùng mã trong `commit.txt` tương ứng, chạy với cùng dữ liệu và so sánh hai tệp `.sha256`.

Giữ Output ở chế độ riêng tư. Nếu tải về máy, đặt Parquet cùng tệp mã băm vào `data/interim/`, các tệp còn lại vào `artifacts/`. Tránh ghi đè cấu hình gốc của dự án.

[Báo cáo Ngày 1](../reports/day-01/README.md) · [Báo cáo Ngày 2](../reports/day-02/README.md) · [Báo cáo Ngày 3](../reports/day-03/README.md) · [Báo cáo Ngày 4](../reports/day-04/README.md) · [Báo cáo Ngày 5](../reports/day-05/README.md) · [Báo cáo Ngày 6](../reports/day-06/README.md) · [Báo cáo Ngày 7](../reports/day-07/README.md) · [Báo cáo Ngày 8](../reports/day-08/README.md) · [Báo cáo Ngày 9](../reports/day-09/README.md) · [Báo cáo Ngày 10](../reports/day-10/README.md) · [Trang dự án](../README.md)
