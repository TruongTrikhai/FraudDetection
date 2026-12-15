# Fraud Detection · Cost-Sensitive, Kaggle + Local

[![Python CI](https://github.com/TruongTrikhai/FraudDetection/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/TruongTrikhai/FraudDetection/actions/workflows/ci.yml)

Dự án phát hiện gian lận trên giao dịch IEEE-CIS. Mục tiêu là so sánh chi phí bỏ sót gian lận và chặn nhầm giao dịch hợp lệ. **Ngày 12** bổ sung lựa chọn xác thực (STEP_UP) và kiểm tra [27 kịch bản chi phí](reports/sensitivity.md) trên Calibration. Xác thực là mô phỏng. Test dành cho Ngày 13.

## Tiến độ

| Phần | Báo cáo | Trạng thái |
| --- | --- | --- |
| Ngày 1 | [Khung dự án, cấu hình, CI, ghép dữ liệu và notebook](reports/day-01/README.md) | CI đạt. Đã kiểm tra SHA-256 trên Kaggle và bản tải về |
| Ngày 2 | [Phân tập theo thời gian và EDA](reports/day-02/README.md) | Đúng 70/10/20, không chồng lấn. Calibration có 2.061 ca gian lận |
| Ngày 3 | [Tạo UID và kiểm tra chất lượng](reports/day-03/README.md) | Độ phủ 88,45% trên Train và Calibration. Đã kiểm tra độc lập với dữ liệu tương lai |
| Ngày 4 | [Hàm đánh giá và hai mô hình cơ sở B0/B1](reports/day-04/README.md) | Đã đánh giá 59.054 giao dịch Calibration và kiểm tra lại từ tệp dự đoán |
| Ngày 5 | [Ngưỡng cố định B2 và block bootstrap](reports/day-05/README.md) | Đã xét 58.286 phương án và chạy 5.000 lần lấy mẫu theo khối thời gian |
| Ngày 6 | [Lịch sử theo UID và DeviceInfo](reports/day-06/README.md) | 18 đặc trưng cho 590.540 giao dịch. Đã kiểm tra biên thời gian và giao dịch cùng giây |
| Ngày 7 | [Mức chênh lệch số tiền và bối cảnh giao dịch](reports/day-07/README.md) | 40 cột mới, 58 đặc trưng tổng cộng. Đã phân biệt UID mới, UID thiếu và UID quay lại |
| Ngày 8 | [Kiểm tra rò rỉ và so sánh từng nhóm](reports/day-08/README.md) | Lịch sử Train giữ nguyên khi thay đổi tương lai. B2 có chi phí thấp nhất trên Calibration |
| Ngày 9 | [Optuna, kiểm định theo thời gian và chọn mô hình](reports/day-09/README.md) | 60 lần thử trên GPU T4. LightGBM giảm 3,80% chi phí kiểm định trong Train. B2 rẻ hơn 795,68 USD trên Calibration |
| Ngày 10 | [Hiệu chỉnh xác suất và biểu đồ độ tin cậy](reports/day-10/README.md) | Platt có Brier thấp nhất trên 35.433 dòng ngoài mẫu. Điểm thô có ECE thấp nhất với 10 khoảng |
| Ngày 11 | [Ngưỡng động và chi phí M2, M3](reports/day-11/README.md) | M3 giảm 1.032,00 USD (0,86%) trên 35.433 giao dịch. Khoảng 95% chứa 0, chưa thể kết luận M3 tốt hơn trên dữ liệu mới |
| Ngày 12 | [Ba hành động và độ nhạy](reports/day-12/README.md) | M4 xác thực 12,86% giao dịch ở kịch bản cơ sở. Chi phí mô phỏng thấp hơn M3 44.700,70 USD (37,39%) |

Mỗi ngày có một báo cáo tại `reports/day-XX/README.md`. Mỗi phần được cập nhật ngay khi hoàn thành, kèm tệp đã tạo, cách kiểm tra, kết quả và việc còn chờ.

## Luồng dữ liệu

[Notebook Kaggle](notebooks/00_setup.ipynb) gọi [mã xử lý bằng Polars](src/fraud_detection/ingest.py) để ghép `train_transaction.csv` với `train_identity.csv` theo `TransactionID`. Mỗi giao dịch được giữ lại kể cả khi thiếu thông tin định danh. Đầu ra là `data/interim/merged.parquet` và mã SHA-256 để so sánh giữa các lần chạy.

[Notebook Ngày 2](notebooks/01_eda_oot_split.ipynb) tạo `data/interim/split_index.parquet` và báo cáo EDA, sau đó vẽ biểu đồ. Các giao dịch cùng giây luôn thuộc cùng một tập. Mốc ngày trên báo cáo là thời gian giả lập.

[Notebook Ngày 3](notebooks/02_uid_quality.ipynb) tạo `data/interim/uid_index.parquet` theo từng giao dịch, kiểm tra số lần xuất hiện của UID và so sánh thuộc tính thẻ, địa chỉ trên Train và Calibration.

[Notebook Ngày 4](notebooks/03_baselines.ipynb) huấn luyện B0 và B1 trên Train, tính PR-AUC, recall khi FPR ≤ 1%, Brier và thiệt hại mô phỏng trên Calibration. Cả hai mô hình dùng 432 đặc trưng gốc, chưa dùng UID.

[Notebook Ngày 5](notebooks/04_threshold_bootstrap.ipynb) tạo lại dự đoán Ngày 4, chọn một ngưỡng cho B2 và lấy mẫu cặp theo khối 24 giờ để so sánh với B1.

[Notebook Ngày 6](notebooks/05_velocity.ipynb) ghi `data/interim/velocity.parquet` với số giao dịch và tổng tiền trong 1 giờ, 6 giờ, 24 giờ, 7 ngày cùng thời gian từ lần giao dịch gần nhất theo từng khóa. Mỗi cửa sổ loại cả giây hiện tại. Các dòng thiếu khóa không dùng chung lịch sử.

[Notebook Ngày 7](notebooks/06_deviation_context.ipynb) ghi `data/interim/features.parquet` gồm các cột Ngày 6, các mốc so sánh số tiền và các cờ trạng thái khóa. Mốc theo sản phẩm chỉ dùng các giao dịch cùng ProductCD trước giây hiện tại. Xem [danh mục và quy ước](reports/day-07/README.md).

[Notebook Ngày 8](notebooks/07_ablation.ipynb) kiểm tra tính độc lập của 58 cột với dữ liệu tương lai rồi huấn luyện lại B2 và ba phiên bản lần lượt thêm Velocity, Deviation hoặc Context. Mỗi cấu hình dùng cùng Train, cùng Calibration và cùng quy tắc chọn ngưỡng.

[Notebook Ngày 9](notebooks/08_tuning.ipynb) thử LightGBM, LightGBM có trọng số bằng số tiền và CatBoost. Mỗi lượt học từ đầu Train đến một mốc muộn dần, chọn ngưỡng trên khối kế tiếp và đo chi phí trên khối sau đó. Notebook lưu tham số, bảng mã, mô hình, xác suất thô trên Calibration và báo cáo chi tiết.

[Notebook Ngày 10](notebooks/09_calibration.ipynb) giữ nguyên điểm LightGBM của phiên GPU 14. Mỗi bộ hiệu chỉnh chỉ học trên lịch sử trước khối chấm. Giữ riêng xác suất ngoài mẫu để phân tích trên Calibration và bộ Platt học lại trên toàn bộ Calibration để dùng cho giao dịch về sau.

[Notebook Ngày 11](notebooks/10_decision_engine.ipynb) tái lập xác suất Platt của phiên 16. M2 khóa ngưỡng 16,27% trên 23.621 dòng đầu. [Bộ quyết định M3](app/decision_engine.py) tính ngưỡng riêng cho từng giao dịch. Trên ba khối tiếp theo, M3 chặn nhầm ít hơn 62 giao dịch và bỏ lọt thêm 11 ca gian lận. Xem [chi phí và giới hạn của phép so sánh](reports/day-11/README.md).

[Notebook Ngày 12](notebooks/11_sensitivity.ipynb) so sánh M2, M3 và M4 trên cùng 35.433 giao dịch. M4 chọn duyệt, xác thực hoặc chặn. [Kịch bản cơ sở](config.yaml) giả định phí 1 USD mỗi lượt xác thực, ngăn 70% giao dịch gian lận trong nhóm này và khiến 5% khách hợp lệ bỏ giao dịch. IEEE-CIS không cung cấp kết quả xác thực. Xem [bảng độ nhạy và các điểm hòa vốn](reports/sensitivity.md).

Xem [hướng dẫn chạy riêng trên Kaggle](notebooks/README.md) để thêm dữ liệu cuộc thi, chạy lại và lưu Output. GitHub chỉ nhận mã nguồn, cấu hình và tài liệu. Không đưa dữ liệu thi hoặc tệp Parquet lên repo.

## Chạy trên máy cá nhân

Dùng Python 3.12 và uv. Kiểm thử tự tạo dữ liệu giả lập nên có thể chạy ngay sau khi clone dự án. Trong PowerShell, nếu chưa cài uv, có thể cài riêng vào thư mục dự án.

```powershell
python -m pip install --target .tools uv==0.13.15
$env:Path = "$PWD\.tools\bin;$env:Path"
```

Nếu đã có `.tools/bin/uv.exe`, chỉ cần chạy lại dòng thêm đường dẫn khi mở phiên PowerShell mới. Từ thư mục gốc, chạy các lệnh sau.

```powershell
uv sync --locked
uv run --locked pre-commit install
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pytest
```

Huấn luyện bằng [GPU trên Kaggle](notebooks/README.md). Lệnh `uv run --locked make reproduce` dùng GPU OpenCL hỗ trợ FP64 và đầu ra phiên 14 ở `artifacts/day-09-gpu/` để ghi báo cáo vào `artifacts/day-12/README.md`. Trên Windows có MinGW, dùng `mingw32-make`. Máy chỉ kiểm thử hoặc kiểm tra lại kết quả không cần GPU.

Để kiểm tra xác suất, quyết định và chỉ số đã lưu, chạy `uv run --locked python -X utf8 -m app.day12 --verify-only`. Có thể thêm `--report-dir` trỏ tới thư mục Output đã tải về. Để chạy riêng một ngày từ Ngày 2 đến Ngày 11, dùng đích Make tương ứng, ví dụ `make reproduce-day11`. Khi chạy lại Ngày 9, dùng `reproduce-day09 REPORT_DIR=artifacts/day-09-new` để bảo toàn bản gốc phiên 14.

## Cấu trúc dự án

| Đường dẫn | Nội dung |
| --- | --- |
| [config.yaml](config.yaml) | Seed, tỷ lệ chia theo thời gian, chi phí và độ trễ nhãn |
| [src/fraud_detection/](src/fraud_detection/) | Mã dùng chung giữa máy cá nhân và Kaggle |
| [tests/](tests/) | Kiểm thử cấu hình, ghép bảng, phân tập, EDA, UID, mô hình, phép đo và rò rỉ thời gian |
| [notebooks/](notebooks/) | Notebook điều phối và hướng dẫn Kaggle |
| [reports/](reports/) | Báo cáo theo ngày và từng phần |
| `data/`, `artifacts/` | Dữ liệu và tệp kết quả lưu riêng |
| `app/` | Dành cho giai đoạn triển khai dịch vụ |

## Giới hạn của UID

UID ghép từ `card1`, `addr1` và `TransactionDT // 86400 - D1` chỉ là khóa gần đúng cho lịch sử giao dịch. [Kiểm tra Ngày 3](reports/day-03/README.md) cho thấy 2.736 trong 69.057 UID lặp (3,96%) có ít nhất một thuộc tính khác nhau giữa các giao dịch. Chưa có mã khách hàng chuẩn để kết luận những trường hợp này là gộp nhầm. Phải giữ riêng các giao dịch thiếu UID khi tính lịch sử.

## Quy ước đánh giá

Chỉ dùng Train và Calibration để chọn tham số. Tập Test theo thời gian được giữ riêng cho lần đánh giá cuối ở Ngày 13. Chỉ công bố số đo mô hình sau khi tái lập bằng `make reproduce`.

Trong [bảng đối chiếu Ngày 4](reports/day-04/README.md), tại ngưỡng 0,5, XGBoost phát hiện 838 ca và LightGBM phát hiện 798 ca. LightGBM có tổng thiệt hại mô phỏng thấp hơn 3.183,18 USD do giá trị các giao dịch bị bỏ sót thấp hơn. Đây là kết quả trên Calibration với giả định chi phí trong [config.yaml](config.yaml).

Ở [Ngày 5](reports/day-05/README.md), giảm ngưỡng của LightGBM từ 0,5 xuống khoảng 0,12127 giúp phát hiện thêm 470 ca, đồng thời chặn nhầm thêm 1.261 giao dịch. Tổng thiệt hại mô phỏng giảm 52.130,03 USD (21,84%). B2 được chọn và đánh giá trên cùng Calibration nên chưa thể suy ra mức giảm trên dữ liệu tương lai.

Trong [so sánh Ngày 8](reports/day-08/README.md), chi phí mô phỏng của B2 là 186.574,40 USD. Khi thêm riêng Velocity, Deviation hoặc Context, chi phí tăng lần lượt 6.301,45 USD, 1.289,11 USD và 3.327,58 USD. Cả ba cấu hình đều chặn nhầm ít hơn nhưng bỏ sót nhiều gian lận hơn. Kết quả này chỉ áp dụng cho từng nhóm riêng với cấu hình LightGBM hiện tại.
