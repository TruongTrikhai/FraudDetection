# Ngày 17 · Giải thích điểm rủi ro bằng tiếng Việt

[Trang dự án](../../README.md) · [Mô hình Ngày 9](../day-09/README.md) · [Chính sách M4](../day-12/README.md) · [API Ngày 16](../day-16/README.md)

**Kết quả ngày 16/12/2026.** Tổng đóng góp và giá trị nền khớp điểm thô trong ngưỡng kiểm tra trên cả 59.054 giao dịch Calibration. Toàn bộ 256 quyết định M4 được kiểm tra qua API giữ nguyên. [Số liệu tổng hợp](reasons.json) · [Swagger trên máy](http://127.0.0.1:8000/docs)

## Phần 1 · Chọn các yếu tố làm tăng điểm

[API](../../app/main.py) trả thêm `explanation` trong kết quả `POST /score` cho cả ba hành động. [Bộ giải thích](../../app/explainer.py) dùng đúng ma trận đầu vào của LightGBM. `predict(X, pred_contrib=True)` trả về đóng góp của từng cột và một giá trị nền ở cuối. Giá trị nền không tham gia xếp hạng.

`explanation.reasons` giữ tối đa ba cột có đóng góp **lớn hơn 0**, xếp từ lớn đến nhỏ. Khi bằng nhau, cột đứng trước trong bộ mã hóa được ưu tiên. Nếu chỉ có một hoặc hai đóng góp dương, API trả đúng số đó. Nếu không có, danh sách rỗng.

| Trường | Ý nghĩa |
| --- | --- |
| `feature` | Tên cột mô hình dùng, không kèm giá trị giao dịch. |
| `code` | Mã của đặc trưng đã biết hoặc mã chung `ANONYMOUS` cho các cột ẩn danh. |
| `label` | Nhãn tiếng Việt dùng để hiển thị. |
| `contribution` | Mức tăng trên thang điểm thô của LightGBM, tính bằng log-odds. |

Mỗi cột ẩn danh vẫn giữ vị trí riêng trong danh sách. Chẳng hạn, nếu `C14` và `V294` cùng xuất hiện thì cả hai mang mã `ANONYMOUS`. Không suy đoán hành vi của khách hàng từ tên cột hoặc chiều đóng góp.

## Phần 2 · Ánh xạ và kiểm tra tổng

Các nhãn tiếng Việt bao phủ số tiền, thời điểm, nhóm sản phẩm, tên miền email, thông tin thiết bị và các đặc trưng hành vi của [Ngày 7](../day-07/README.md). Ví dụ, `uid_txn_count_1h` là “Số giao dịch của cùng UID trong 1 giờ qua”. Mô hình M4 đã chốt chỉ dùng 432 cột thô. Các đặc trưng lịch sử Redis chưa đi vào mô hình, nên không được đưa vào danh sách lý do.

Với mỗi giao dịch, API cộng giá trị nền và **tất cả** đóng góp, kể cả các giá trị âm, rồi đối chiếu với `predict(X, raw_score=True)`. Sai số tuyệt đối phải dưới `1e-9`. API còn kiểm tra sigmoid của điểm thô khớp với xác suất trước Platt với sai số dưới `1e-12`. Có thể kiểm tra lại bằng các trường trong phản hồi.

```text
raw_score ≈ base_value + tổng contribution trong reasons + other_contribution
```

`other_contribution` là tổng có dấu của tất cả cột còn lại. Một đóng góp dương không phải phần trăm xác suất gian lận và không chứng minh nguyên nhân. M4 vẫn chọn hành động dựa trên xác suất đã hiệu chỉnh và chi phí kỳ vọng. Do đó ngay cả giao dịch được duyệt cũng có thể có yếu tố làm tăng điểm.

Nếu kết quả thiếu cột, chứa giá trị không hữu hạn hoặc không khớp điểm thô, API trả HTTP 503 với mã `SCORING_FAILED_AFTER_RECORDING`. Redis đã ghi giao dịch, cần đối soát mã gốc trước khi thử lại.

## Phần 3 · Đối chiếu với mô hình Kaggle

[Chương trình tái lập](../../app/day17.py) dùng mô hình đã xác minh từ Kaggle phiên 21 và cùng cách mã hóa như Ngày 13. Chương trình tính đóng góp theo lô trên toàn bộ Calibration. Với 256 giao dịch đầu, chương trình còn gửi từng giao dịch qua FastAPI và Redis, rồi xếp hạng độc lập từ kết quả theo lô để kiểm tra tên cột, thứ tự và mức đóng góp.

| Phạm vi | Kết quả |
| --- | ---: |
| Giao dịch Calibration đạt kiểm tra tổng | 59.054/59.054 |
| Sai số tuyệt đối lớn nhất khi cộng giá trị nền và 432 đóng góp | 1,29 × 10⁻¹² |
| Sai số lớn nhất giữa sigmoid của điểm thô và xác suất trước Platt trên Kaggle | 1,11 × 10⁻¹⁶ |
| Sai số lớn nhất khi đối chiếu điểm thô, giá trị nền và tổng từ phản hồi API | 1,23 × 10⁻¹³ |
| Đóng góp dương khớp thứ tự và giá trị trong 256 phản hồi | 768/768 |
| Quyết định M4 khớp Kaggle | 211 duyệt, 40 xác thực, 5 chặn |

**Giới hạn diễn giải.** Trong 768 lý do, 479 thuộc nhóm ẩn danh. Tên cột giúp đối chiếu với mô hình nhưng không đủ để xác định nguyên nhân giao dịch đáng ngờ. Một trường bị thiếu cũng có thể đóng góp dương. Không dùng danh sách này để kết luận khách hàng gian lận. Phép kiểm tra chỉ dùng Calibration, không huấn luyện lại hay chấm lại Test.

## Phần 4 · Dùng thử và tái lập

Khởi động API theo [hướng dẫn Ngày 16](../day-16/README.md). Nếu Uvicorn đã chạy trước khi cập nhật mã, khởi động lại để nạp phiên bản 1.1. Mở [Swagger](http://127.0.0.1:8000/docs) hoặc chạy ví dụ sau trong PowerShell. Lệnh ghi một giao dịch giả lập vào Redis. Mỗi lần thử cần mã giao dịch mới.

```powershell
$body = @{
    TransactionID = Get-Random -Minimum 100000000 -Maximum 200000000
    TransactionDT = 86400
    TransactionAmt = 125.50
} | ConvertTo-Json
$result = Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8000/score' -ContentType 'application/json' -Body $body
$result.explanation.reasons | Format-Table feature, code, label, contribution
$result.explanation | Select-Object raw_score, base_value, other_contribution
```

Đã chạy ví dụ này qua Uvicorn trên Windows PowerShell. Ba cột đứng đầu lần lượt là `C14`, `C13` và `V294`, đều mang mã `ANONYMOUS`. Phản hồi khai báo UTF-8 để PowerShell hiển thị đúng dấu tiếng Việt. Ví dụ chỉ gửi ba trường bắt buộc, vì vậy nhiều giá trị đầu vào của mô hình bị thiếu.

Để tái lập kết quả, dùng các tệp của Ngày 16, gồm bộ mô hình, `calibration/decisions.parquet` và `data/interim/merged.parquet`. Phép thử dùng vùng khóa Redis riêng và dọn khóa khi kết thúc. Chỉ số tổng hợp được ghi vào `artifacts/day-17/`.

```powershell
uv sync --locked
docker compose up -d --wait redis
$env:FRAUD_REDIS_REQUIRED = "1"
uv run --locked pytest -q -W error tests/test_explainer.py tests/test_api.py
uv run --locked mingw32-make reproduce-day17
```

Trên Linux dùng `uv run --locked make reproduce-day17`. [Kiểm thử giải thích](../../tests/test_explainer.py) và [kiểm thử API](../../tests/test_api.py) bao gồm trường hợp hòa điểm, thiếu đóng góp dương, giá trị không hữu hạn và tổng sai. Trên máy cá nhân, cả 44 kiểm thử của hai tệp và toàn bộ 273 kiểm thử dự án đều đạt. Đã kiểm tra phản hồi HTTP thật qua Uvicorn, chạy lại phép đối chiếu Ngày 16 và kiểm tra mã cùng định dạng bằng Ruff.
