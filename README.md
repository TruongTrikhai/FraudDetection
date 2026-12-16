# Fraud Detection · Cost-Sensitive, Kaggle + Local

[![Python CI](https://github.com/TruongTrikhai/FraudDetection/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/TruongTrikhai/FraudDetection/actions/workflows/ci.yml)

Dự án phát hiện gian lận trên giao dịch IEEE-CIS. Mục tiêu là giảm tổng chi phí bỏ lọt gian lận, chặn nhầm và xác thực bổ sung. [Báo cáo Ngày 13](reports/day-13/README.md) chốt kết quả trên 20% giao dịch cuối theo thời gian.

## Kết quả

Kaggle phiên 21 đã chấm một lần trên **118.108 giao dịch Test**, gồm 4.064 ca gian lận (3,44%). Mọi chính sách dùng cùng giao dịch và cùng chi phí sai sót. B2 là LightGBM dùng ngưỡng tối ưu trên Calibration. Các số tiền trong bảng tính bằng USD. Chênh lệch dương nghĩa là tiết kiệm so với B2.

| Mã | Cấu hình | Chi phí | Khoảng 95% của chi phí | B2 trừ chi phí | Khoảng 95% của chênh lệch |
| --- | --- | ---: | ---: | ---: | ---: |
| B0 | XGBoost, ngưỡng 0,5 | 465.255,10 | 414.364,21 đến 519.333,42 | −27.498,08 | −59.123,05 đến 1.725,54 |
| B1 | LightGBM, ngưỡng 0,5 | 475.688,57 | 422.959,13 đến 530.741,13 | −37.931,55 | −72.270,65 đến −6.586,87 |
| B2 | LightGBM, ngưỡng 0,12451 | 437.757,02 | 403.221,76 đến 473.182,66 | 0,00 | 0,00 đến 0,00 |
| M0 | LightGBM tinh chỉnh, ngưỡng 0,5 | 480.400,32 | 430.966,01 đến 532.276,44 | −42.643,30 | −73.795,11 đến −12.576,48 |
| M1 | M0, ngưỡng 0,09126 | 445.153,38 | 412.669,55 đến 479.500,89 | −7.396,36 | −21.733,17 đến 8.399,44 |
| M2 | Platt, ngưỡng 0,16270 | 417.674,28 | 380.951,05 đến 457.087,45 | +20.082,74 | 5.302,60 đến 34.065,00 |
| M3 | Platt, ngưỡng theo số tiền | 416.961,20 | 382.972,87 đến 452.780,16 | +20.795,82 | 9.362,66 đến 32.105,32 |
| M4 | Platt, thêm xác thực mô phỏng | **275.120,21** | 254.949,96 đến 296.114,28 | **+162.636,81** | **142.526,60 đến 183.373,93** |

**Cách đọc dòng B2.** Chi phí B2 thay đổi giữa 5.000 mẫu bootstrap theo khối 24 giờ, với khoảng 95% từ 403.221,76 đến 473.182,66 USD. Cột cuối lấy chênh lệch trên cùng các khối cho mỗi cặp. B2 trừ chính nó luôn bằng 0, nên cả hai đầu khoảng đều bằng 0.

**Nếu chỉ duyệt hoặc chặn**, M3 có chi phí thấp nhất, giảm 4,75% so với B2. M3 chặn nhầm ít hơn 1.114 giao dịch và bỏ lọt thêm 149 ca gian lận. So riêng M3 với M2, chi phí giảm 713,08 USD nhưng khoảng 95% từ −9.787,41 đến 13.029,69 USD chứa 0.

**Nếu thêm xác thực**, M4 giảm 37,15% chi phí mô phỏng so với B2. Trong đó 141.840,99 USD đến từ bước M3 sang M4. M4 yêu cầu xác thực 17.629 giao dịch (14,93%). [Kịch bản cơ sở](config.yaml) giả định phí 1 USD mỗi lượt, ngăn 70% gian lận và khiến 5% khách hợp lệ trong nhóm xác thực bỏ giao dịch. IEEE-CIS không có kết quả xác thực để kiểm chứng khoản tiết kiệm này.

Điểm LightGBM tinh chỉnh đạt PR-AUC 0,509266 và Recall 42,08% tại FPR ≤ 1%. Platt giữ nguyên thứ hạng nhưng Brier trên Test tăng từ 0,022758 lên 0,023089. Recall tại giới hạn FPR là chỉ số mô tả đường ROC. Các hành động trong bảng dùng ngưỡng đã chốt trước khi mở Test.

[Bảng chỉ số đầy đủ](reports/day-13/results.md) · [Biểu đồ và khoảng bootstrap](reports/day-13/ablation.png) · [Số liệu tổng hợp](reports/day-13/metrics.json) · [Độ nhạy trên Calibration](reports/sensitivity.md)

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
| Ngày 13 | [Đánh giá cuối B0 đến M4](reports/day-13/README.md) | Chấm Test một lần. M3 giảm 4,75% so với B2. M4 giảm 37,15% theo giả định xác thực |
| Ngày 14 | [Redis Feature Store](reports/day-14/README.md) | Cả 58 đặc trưng trực tuyến khớp Polars trên 4.096 giao dịch đầu Train. Sai số tuyệt đối lớn nhất bằng 0 |
| Ngày 15 | [Đối chiếu Redis với Polars](reports/day-15/README.md) | Khớp 58 đặc trưng trên 1.000 giao dịch ngẫu nhiên và toàn bộ 413.378 giao dịch Train. Sai số tuyệt đối lớn nhất bằng 0 |
| Ngày 16 | [FastAPI và chính sách M4](reports/day-16/README.md) | API khớp 256/256 quyết định đầu Calibration trên Kaggle, gồm 211 duyệt, 40 xác thực và 5 chặn |
| Ngày 17 | [Giải thích điểm rủi ro](reports/day-17/README.md) | Đối chiếu tổng đóng góp trên 59.054 giao dịch Calibration. Cả 768 lý do trong 256 phản hồi API khớp thứ tự và giá trị |
| Ngày 18 | [Độ trễ API và nhật ký quyết định](reports/day-18/README.md) | Đo 10.000 yêu cầu sau khởi động. Với 4 người dùng đồng thời, p95 là 26,75 ms và thông lượng đạt 184,31 yêu cầu/giây trên máy thử |
| Ngày 19 | [Theo dõi phân phối đầu vào](reports/day-19/README.md) | 25 trong 431 cột có PSI > 0,2 ít nhất một lần. Năm cột vượt ngưỡng trong cả ba khoảng của Calibration |
| Ngày 20 | [Giám sát với nhãn trễ 30 ngày](reports/day-20/README.md) | PR-AUC giảm giữa hai tuần đủ nhãn. Chưa xác định được thời điểm hiệu chỉnh xác suất bắt đầu suy giảm |
| Ngày 21 | [Phát lại giao dịch và dashboard Streamlit](reports/day-21/README.md) | Qua 462 yêu cầu HTTP, cả 118.108 quyết định khớp Kaggle. Đủ SHAP cho 2.566 giao dịch bị chặn |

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

[Notebook Ngày 13](notebooks/12_final_evaluation.ipynb) huấn luyện B0 trên Tesla T4, dùng lại mô hình LightGBM phiên 14 và Platt phiên 16. Kiểm tra Calibration trước khi mở Test. Ghi hành động vào tệp riêng trước khi ghép nhãn và tính chi phí. Mỗi cặp dùng 5.000 lần lấy mẫu từ 42 khối thời gian 24 giờ.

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

Sau khi công bố kết quả, `uv run --locked make reproduce` dựng lại báo cáo và biểu đồ từ [bảng tổng hợp](reports/day-13/metrics.json) vào `artifacts/day-13/`. Không cần dữ liệu cá nhân hay GPU cho bước này. Trên Windows có MinGW, dùng `mingw32-make`.

Nếu có Output gốc, chạy `uv run --locked python -X utf8 -m app.day13 --verify-only --report-dir artifacts/kaggle/output-v21` để kiểm tra mã băm mà không chấm lại Test. Để chạy riêng một ngày từ Ngày 2 đến Ngày 12, dùng đích Make tương ứng, ví dụ `make reproduce-day12`. Khi chạy lại Ngày 9, dùng `reproduce-day09 REPORT_DIR=artifacts/day-09-new` để bảo toàn bản gốc phiên 14.

### Lịch sử giao dịch trên Redis

Từ Ngày 14, các kiểm thử tích hợp cần Docker Compose. Nếu Redis chưa chạy, pytest mặc định bỏ qua các kiểm thử cần kết nối. Để yêu cầu chạy đầy đủ như GitHub Actions, dùng các lệnh sau trong PowerShell.

```powershell
docker compose up -d --wait redis
$env:FRAUD_REDIS_REQUIRED = "1"
uv run --locked pytest -q tests/test_feature_store.py tests/test_parity.py
```

Nếu đã có `merged.parquet` và `split_index.parquet` của Ngày 2 trong `data/interim/`, dùng một trong hai lệnh sau.

- `uv run --locked make reproduce-day14` kiểm tra phần đầu Train và [cách lưu lịch sử trên Redis](reports/day-14/README.md).
- `uv run --locked make reproduce-day15` đối chiếu [mẫu ngẫu nhiên và toàn bộ Train](reports/day-15/README.md) với ngưỡng sai số tuyệt đối dưới `1e-6`.

Nếu chạy API, giữ Redis hoạt động. Khi dùng xong, dừng Redis bằng `docker compose stop redis`.

### Chạy API quyết định giao dịch

Đặt `lightgbm.txt`, `encoder.json`, `calibrator.json` và `config.yaml` của Kaggle Output phiên 21 trong `artifacts/kaggle/output-v21/`. Các tệp này được giữ riêng. API kiểm tra mã SHA-256 trước khi nhận giao dịch.

```powershell
docker compose up -d --wait redis
uv run --locked uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Mở [Swagger](http://127.0.0.1:8000/docs) hoặc [kiểm tra dịch vụ](http://127.0.0.1:8000/health). `POST /score` nhận dữ liệu thô và trả xác suất trước và sau Platt, quyết định M4, chi phí kỳ vọng và thông tin lịch sử UID. Xem [giao dịch mẫu, cách xử lý lỗi và cách tái lập Ngày 16](reports/day-16/README.md).

Từ Ngày 17, `explanation.reasons` liệt kê tối đa ba cột làm tăng điểm thô của LightGBM nhiều nhất. Mỗi lý do có nhãn tiếng Việt và mức đóng góp trên thang log-odds. Các cột ẩn danh dùng chung mã `ANONYMOUS`. Xem [cách đọc lời giải thích và kiểm tra tổng](reports/day-17/README.md).

### Độ trễ và nhật ký quyết định

API ghi từng quyết định hợp lệ vào hàng đợi trong RAM. Luồng nền ghi Parquet theo lô vào `artifacts/decision-log/`. Dừng Uvicorn bình thường để ghi nốt lô cuối. Nếu tiến trình bị dừng đột ngột, các bản ghi còn trong RAM có thể bị mất.

Đã đo `POST /score` trên máy Windows 11, CPU i5-12500H, Redis trong Docker Desktop, với SHAP và ghi log nền đang bật.

| Người dùng Locust | Yêu cầu sau khởi động | p50 (ms) | p95 (ms) | p99 (ms) | Lỗi HTTP |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2.000 | 9,87 | 13,14 | 16,21 | 0 |
| 4 | 8.000 | 20,94 | 26,75 | 34,50 | 0 |

Chạy `uv run --locked --group benchmark make reproduce-day18` để đo lại. Xem [cấu hình máy và độ trễ từng bước](reports/day-18/README.md) cùng [số liệu tổng hợp](reports/day-18/benchmark.json).

## Giám sát theo tuần

Chạy `make reproduce-day19` rồi mở `artifacts/day-19/drift.html` trong trình duyệt. [Báo cáo HTML ngoại tuyến](reports/day-19/drift.html) và [bảng chỉ số JSON](reports/day-19/drift.json) dùng cùng 413.378 giao dịch Train để đối chiếu với từng tuần Calibration. Evidently chạy trong môi trường riêng. Hai tuần đủ có 21 và 12 cột cảnh báo. Khoảng cuối chưa đủ tuần có 6 cột cảnh báo.

Các cột `id_13`, `id_31`, `M1`, `M2` và `M3` có PSI > 0,2 trong cả ba khoảng. [README Ngày 19](reports/day-19/README.md) trình bày cách tính, tỷ lệ thiếu và giới hạn diễn giải khi chưa có nhãn.

### Khi nhãn đến sau 30 ngày

Chạy `make reproduce-day20` để theo dõi điểm LightGBM thô đã lưu trên Calibration. Chỉ tính chỉ số cho giao dịch đủ 30 ngày tuổi tại thời điểm quan sát giả lập. Khi kết thúc Calibration, cả 59.054 giao dịch đều đang chờ nhãn. Sau khi nhận đủ nhãn cho hai tuần đầu, PR-AUC giảm từ 0,7007 xuống 0,5921. Khoảng bootstrap 95% của thay đổi ECE10 từ −0,004169 đến +0,003126 chứa 0.

[Biểu đồ hiệu năng](reports/day-20/performance.png) · [Cách mô phỏng và giới hạn](reports/day-20/README.md) · [Chỉ số theo ngày và tuần](reports/day-20/metrics.json)

## Dashboard Streamlit

[Trình mô phỏng](src/stream_simulator.py) phát lại các giao dịch Test theo thời gian qua FastAPI nội bộ, dùng quyết định M4 đã lưu trước khi mở nhãn ở Ngày 13. Dashboard cho phép theo dõi luồng, xem SHAP cho giao dịch bị chặn, thay đổi giả định chi phí và kiểm tra biến động phân phối. Thay đổi trên màn hình không ghi vào cấu hình hoặc đánh giá lại Test.

Khi đã có [dữ liệu và tệp mô hình riêng](reports/day-21/README.md), chạy `docker compose up -d --wait redis`, `make reproduce-day21`, sau đó `make dashboard` và mở [127.0.0.1:8501](http://127.0.0.1:8501). Có thể xem lại phiên đã lưu với riêng lệnh `make dashboard`.

[Ảnh minh họa trên dữ liệu giả lập](reports/day-21/preview.png) · [Kết quả đối chiếu](reports/day-21/summary.json) · [Hướng dẫn từng tab](reports/day-21/README.md)

## Cấu trúc dự án

| Đường dẫn | Nội dung |
| --- | --- |
| [config.yaml](config.yaml) | Seed, tỷ lệ chia theo thời gian, chi phí và độ trễ nhãn |
| [src/fraud_detection/](src/fraud_detection/) | Mã dùng chung giữa máy cá nhân và Kaggle |
| [tests/](tests/) | Kiểm thử cấu hình, ghép bảng, phân tập, EDA, UID, mô hình, phép đo và rò rỉ thời gian |
| [notebooks/](notebooks/) | Notebook điều phối và hướng dẫn Kaggle |
| [reports/](reports/) | Báo cáo theo ngày và từng phần |
| `data/`, `artifacts/` | Dữ liệu và tệp kết quả lưu riêng |
| [app/](app/) | FastAPI, bộ quyết định, chương trình đánh giá, kho đặc trưng Redis và nhật ký Parquet |
| [benchmarks/](benchmarks/) | Kịch bản Locust gửi giao dịch qua HTTP |
| [src/monitor.py](src/monitor.py) và [monitoring/](monitoring/) | Giám sát PSI và Wasserstein, môi trường Evidently và kiểm thử |
| [src/stream_simulator.py](src/stream_simulator.py) và [app/dashboard.py](app/dashboard.py) | Phát lại sự kiện qua HTTP và xem kết quả bằng Streamlit |

## Giới hạn của UID

UID ghép từ `card1`, `addr1` và `TransactionDT // 86400 - D1` chỉ là khóa gần đúng cho lịch sử giao dịch. [Kiểm tra Ngày 3](reports/day-03/README.md) cho thấy 2.736 trong 69.057 UID lặp (3,96%) có ít nhất một thuộc tính khác nhau giữa các giao dịch. Chưa có mã khách hàng chuẩn để kết luận những trường hợp này là gộp nhầm. Phải giữ riêng các giao dịch thiếu UID khi tính lịch sử.

## Quy ước đánh giá

Chỉ dùng Train và Calibration để chọn tham số. Tập Test theo thời gian được giữ riêng cho lần đánh giá cuối ở Ngày 13. Chỉ công bố số đo mô hình sau khi tái lập bằng `make reproduce`.

Trong [bảng đối chiếu Ngày 4](reports/day-04/README.md), tại ngưỡng 0,5, XGBoost phát hiện 838 ca và LightGBM phát hiện 798 ca. LightGBM có tổng thiệt hại mô phỏng thấp hơn 3.183,18 USD do giá trị các giao dịch bị bỏ sót thấp hơn. Đây là kết quả trên Calibration với giả định chi phí trong [config.yaml](config.yaml).

Ở [Ngày 5](reports/day-05/README.md), giảm ngưỡng của LightGBM từ 0,5 xuống khoảng 0,12127 giúp phát hiện thêm 470 ca, đồng thời chặn nhầm thêm 1.261 giao dịch. Tổng thiệt hại mô phỏng giảm 52.130,03 USD (21,84%). B2 được chọn và đánh giá trên cùng Calibration nên chưa thể suy ra mức giảm trên dữ liệu tương lai.

Trong [so sánh Ngày 8](reports/day-08/README.md), chi phí mô phỏng của B2 là 186.574,40 USD. Khi thêm riêng Velocity, Deviation hoặc Context, chi phí tăng lần lượt 6.301,45 USD, 1.289,11 USD và 3.327,58 USD. Cả ba cấu hình đều chặn nhầm ít hơn nhưng bỏ sót nhiều gian lận hơn. Kết quả này chỉ áp dụng cho từng nhóm riêng với cấu hình LightGBM hiện tại.
