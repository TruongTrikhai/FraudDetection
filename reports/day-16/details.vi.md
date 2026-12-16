# Ngày 16 · API quyết định giao dịch

[Trang dự án](../../README.md) · [Chính sách M4](../day-12/README.md) · [Đánh giá Ngày 13](../day-13/README.md) · [Đối chiếu Redis](../day-15/README.md)

**Kết quả ngày 16/12/2026.** API khớp cả 256 quyết định đầu Calibration trên Kaggle. [Số liệu tổng hợp](api.json) · [Mở Swagger trên máy đang chạy API](http://127.0.0.1:8000/docs)

## Phần 1 · Dữ liệu đầu vào

[Schema Pydantic v2](../../app/schemas.py) nhận một giao dịch IEEE-CIS thô qua `POST /score`. Ba trường bắt buộc là `TransactionID`, `TransactionDT` và `TransactionAmt`. Các trường khác có thể vắng mặt hoặc bằng `null`. Gửi đủ dữ liệu có sẵn để mô hình có cùng thông tin như khi đánh giá.

- `TransactionID` là mã nguyên không âm. `TransactionDT` là số giây nguyên không âm cùng mốc với luồng IEEE-CIS. `TransactionAmt` là số USD hữu hạn không âm, được chuyển về Float32 như bảng giao dịch Ngày 1.
- Để tạo UID, truyền đủ `card1`, `addr1`, `D1` dưới dạng số nguyên hoặc số thực có phần lẻ bằng 0. Nếu thiếu thành phần, lịch sử UID sẽ để trống. Lịch sử thiết bị và sản phẩm vẫn hoạt động khi có `DeviceInfo` và `ProductCD`.
- API từ chối nhãn `isFraud`, `uid` do bên gọi gửi, đặc trưng tính sẵn và cột lạ. Các trường số không nhận chuỗi hoặc giá trị logic. Không tự đặt ngưỡng tiền để chặn giao dịch.

## Phần 2 · Nạp mô hình và ra quyết định

[API](../../app/main.py) nạp [bộ chấm điểm](../../app/scoring.py) một lần khi khởi động và kiểm tra kết nối Redis. Bốn tệp dưới đây đến từ Kaggle Output phiên 21 trong `artifacts/kaggle/output-v21/`. API đối chiếu từng SHA-256 với [bảng chốt Ngày 13](../day-13/metrics.json). Thiếu tệp, sai mã băm, sai bộ cột hoặc Redis chưa sẵn sàng sẽ làm khởi động thất bại.

| Tệp | Cách sử dụng |
| --- | --- |
| `encoder.json` | Giữ đúng thứ tự 432 cột đầu vào và mã danh mục đã học trên Train. Giá trị thiếu hoặc danh mục chưa từng thấy được mã hóa thành NaN trong ma trận Float32. |
| `lightgbm.txt` | Mô hình LightGBM huấn luyện bằng GPU ở phiên 14 trả xác suất ban đầu `raw_probability`. |
| `calibrator.json` | Platt phiên 16 biến đổi xác suất ban đầu thành `fraud_probability`. |
| `config.yaml` | Giữ nguyên chi phí và tham số xác thực của M4 đã đánh giá ở Ngày 13. |

Sau khi kiểm tra đầu vào, [Redis](../../app/feature_store.py) đọc lịch sử trước giây hiện tại và ghi giao dịch bằng Lua. Trường `history` trả về trạng thái UID và số lần giao dịch trong một giờ trước đó. Mô hình đã chọn chỉ dùng 432 cột thô, nên 58 đặc trưng Redis được tính riêng và không thay đổi điểm LightGBM.

[Bộ quyết định M4](../../app/decision_engine.py) dùng xác suất đã hiệu chỉnh và số tiền để so sánh chi phí kỳ vọng của `APPROVE`, `STEP_UP` và `BLOCK`. API trả hành động trong `action` và ba chi phí USD trong `expected_costs_usd`. **STEP_UP là mô phỏng.** API không gửi yêu cầu xác thực hay thực hiện thanh toán.

## Phần 3 · Đối chiếu API với Kaggle

[Chương trình tái lập](../../app/day16.py) xác minh tệp giao dịch và khóa thời gian, lấy 256 giao dịch đầu **Calibration** rồi gửi tuần tự qua FastAPI TestClient với Redis thật. Điểm và quyết định tham chiếu lấy từ `calibration/decisions.parquet` của phiên 21. Không đọc nhãn khi chấm điểm, không huấn luyện lại và không đánh giá lại Test.

| Kiểm tra | Kết quả |
| --- | ---: |
| Cột đầu vào sau mã hóa so với hàm ngoại tuyến | Khớp 432 cột trên cả 256 dòng |
| Sai số tuyệt đối lớn nhất trước Platt | 0 |
| Sai số tuyệt đối lớn nhất sau Platt | 1,11 × 10⁻¹⁶ |
| Ngưỡng sai số đặt cho hai xác suất | Dưới 10⁻¹² |
| Quyết định M4 trùng Kaggle | 256/256 |
| Duyệt / Xác thực / Chặn | 211 / 40 / 5 |
| Trường lịch sử trả về trùng Polars | 256/256 |

Hai phía đều bắt đầu từ lịch sử rỗng cho đoạn kiểm thử này. Mốc so sánh lịch sử là Polars chạy trên cùng 256 dòng. [Ngày 15](../day-15/README.md) đã kiểm tra cả 58 đặc trưng trên toàn bộ Train. Số liệu ở đây kiểm tra khả năng tái tạo quyết định, không đo hiệu quả phát hiện gian lận trên dữ liệu mới.

[Bộ kiểm thử API](../../tests/test_api.py) dùng Redis thật và mô hình giả lập để chạy trên CI mà không công bố tệp Kaggle. Trên máy cá nhân, 26 kiểm thử API và toàn bộ 255 kiểm thử dự án đều đạt. Ruff kiểm tra mã và định dạng thành công.

## Phần 4 · Chạy và gửi giao dịch

Đặt bốn tệp ở Phần 2 trong `artifacts/kaggle/output-v21/` hoặc trỏ biến môi trường `FRAUD_ARTIFACT_DIR` tới thư mục chứa chúng. Các tệp riêng tư không có trong Git. Để khởi động một phiên mới, chạy từ thư mục gốc trong PowerShell.

```powershell
uv sync --locked
docker compose up -d --wait redis
uv run --locked uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Mở [Swagger](http://127.0.0.1:8000/docs) hoặc dùng cửa sổ PowerShell thứ hai. Ví dụ dưới đây gửi một giao dịch giả lập và ghi vào lịch sử Redis của API.

```powershell
Invoke-RestMethod -Uri 'http://127.0.0.1:8000/health'
$body = @{
    TransactionID = 900001
    TransactionDT = 86400
    TransactionAmt = 125.50
    ProductCD = 'W'
    card1 = 1200
    addr1 = 100
    D1 = 1
    DeviceInfo = 'demo'
} | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8000/score' -ContentType 'application/json' -Body $body | ConvertTo-Json -Depth 4
```

Đã kiểm tra qua Uvicorn trên máy. `/health`, `/docs`, `/openapi.json` và một yêu cầu `POST /score` hợp lệ trả HTTP 200. Gửi lại cùng mã trả 409, số tiền âm trả 422.

| HTTP | Ý nghĩa và cách xử lý |
| --- | --- |
| 409 | `DUPLICATE_TRANSACTION` hoặc `OUT_OF_ORDER`. Kiểm tra mã và thứ tự thời gian theo UID, thiết bị, sản phẩm. |
| 422 | Đầu vào không hợp lệ. Sửa trường được báo lỗi trước khi gửi lại. Chưa ghi Redis. |
| 503 | `REDIS_UNAVAILABLE` hoặc `HISTORY_EXPIRED`. Kiểm tra dịch vụ và khôi phục lịch sử nếu cần. API không trả quyết định khi thiếu lịch sử cần thiết. |
| 503 | `SCORING_FAILED_AFTER_RECORDING` nghĩa là Redis đã ghi giao dịch trước khi mô hình lỗi. Cần đối soát mã gốc. Gửi lại cùng mã sẽ bị phát hiện trùng. |

Để chạy lại kiểm thử, bật Redis như trên. Đối chiếu với Kaggle cần thêm `data/interim/merged.parquet` và `calibration/decisions.parquet` trong thư mục Output. Kết quả mới nằm tại `artifacts/day-16/`.

```powershell
$env:FRAUD_REDIS_REQUIRED = "1"
uv run --locked pytest -q -W error tests/test_api.py
uv run --locked mingw32-make reproduce-day16
```

Với GNU Make trên Linux dùng `uv run --locked make reproduce-day16`. Dịch vụ dành cho máy cá nhân, chưa có xác thực người gọi. Chỉ mở cổng trên `127.0.0.1`. Dừng phiên chạy trong terminal bằng Ctrl+C.
