# Ngày 18 · Độ trễ API và nhật ký quyết định

[Trang dự án](../../README.md) · [FastAPI](../day-16/README.md) · [Giải thích điểm](../day-17/README.md)

**Kết quả ngày 16/12/2026.** Với bốn người dùng đồng thời, API xử lý **184,31 yêu cầu/giây**. 95% yêu cầu hoàn tất trong khoảng **26,75 ms** trở xuống. Cả hai mức tải có tổng cộng 10.500 phản hồi thành công và 10.500 bản ghi quyết định khớp. [Số liệu tổng hợp](benchmark.json)

## Phần 1 · Ghi quyết định bất đồng bộ

[API](../../app/main.py) dành một chỗ trong hàng đợi trước khi cập nhật Redis. Khi M4 đã ra quyết định hợp lệ, API chuyển bản ghi sang [luồng ghi Parquet](../../app/decision_log.py). Yêu cầu HTTP không chờ ghi đĩa. Mỗi tiến trình dịch vụ có một luồng ghi riêng.

- Dịch vụ ghi tệp nén Zstandard ở `artifacts/decision-log/`. Mỗi lô được ghi vào tệp tạm rồi đổi tên thành `.parquet` khi hoàn tất. Tên tệp riêng cho từng lô giúp giữ các lần chạy trước.
- Mặc định mỗi lô chứa tối đa 128 quyết định. Luồng nền chờ tối đa 1 giây từ khi nhận dòng đầu tiên của lô. Giới hạn 4.096 chỗ bao gồm cả yêu cầu đang xử lý và quyết định đang chờ ghi.
- Nhật ký gồm thời gian UTC, mã và thời điểm giao dịch, số tiền, xác suất, chính sách, hành động, chi phí kỳ vọng, thông tin lịch sử UID, các đóng góp và thời gian xử lý. Nhật ký không lưu toàn bộ yêu cầu, nhãn gian lận, giá trị thẻ, email, mã UID hoặc chuỗi mô tả thiết bị. Mã giao dịch và số tiền vẫn là dữ liệu cần giữ riêng.
- Các yêu cầu sai dữ liệu, trùng mã, đến muộn hoặc chấm điểm thất bại không tạo bản ghi quyết định. Khi hết chỗ, yêu cầu mới nhận HTTP 503 trước bước Redis. Lỗi luồng ghi làm `/health` và `/score` báo lỗi.
- Tắt dịch vụ bình thường sẽ ghi nốt lô còn lại. Hàng đợi ở trong RAM. Nếu tiến trình dừng đột ngột hoặc ổ đĩa lỗi, các quyết định đã trả về nhưng chưa ghi xong có thể bị mất. Redis và Parquet không có giao dịch chung.

## Phần 2 · Phương pháp đo

[Chương trình đo](../../app/day18.py) chạy Uvicorn trên cổng tạm của máy và khởi động [Locust](../../benchmarks/locustfile.py) trong tiến trình khác. Cả hai chạy trên cùng máy. Mỗi người dùng ảo gửi tuần tự các giao dịch đầu Calibration qua HTTP thật, chờ xong phản hồi rồi gửi ngay yêu cầu tiếp theo. Mọi người dùng hoàn thành phần khởi động trước khi bắt đầu đo.

Mỗi người phát lại cùng chuỗi với đầy đủ trường thô và một vùng khóa riêng trên cùng Redis. Dịch mã giao dịch để phân biệt các bản sao. Mã này không đi vào LightGBM. Cách làm này giữ nguyên thứ tự và lịch sử cho từng luồng, tránh gửi trùng và cho cả hai mức tải cùng đầu vào. Không tính các bản sao là giao dịch độc lập khi đánh giá mô hình. Không huấn luyện lại, không dùng nhãn và không chấm lại Test.

| Phép đo | Khoảng thời gian được tính |
| --- | --- |
| HTTP toàn yêu cầu | Locust đo từ khi gửi yêu cầu, gồm mã hóa JSON, đến khi nhận đủ nội dung phản hồi. |
| Kho đặc trưng | Tạo UID, chuẩn bị dữ liệu, gọi Redis, tính các đặc trưng bằng Polars và trả lịch sử. |
| Redis | Riêng `pipeline.execute()`, gồm giao tiếp với Redis, Lua và nhận kết quả. Thời gian này đã nằm trong kho đặc trưng. |
| Chờ mô hình | Chờ lấy khóa của mô hình dùng chung. |
| Chấm điểm | Mã hóa, dự đoán LightGBM, Platt, chi phí kỳ vọng, quyết định M4 và tạo kết quả. Loại riêng thời gian chờ khóa và giải thích. |
| Giải thích | Tính điểm thô, đóng góp SHAP, kiểm tra tổng và chọn tối đa ba lý do. |

Với từng mức tải, ghép log máy chủ và kết quả Locust theo mã giao dịch, kể cả phần khởi động. Đối chiếu số lý do, hành động và xác suất với phản hồi và mốc Kaggle. Chỉ công bố khi không có yêu cầu lỗi, bản ghi thiếu hoặc trùng. Tính p50, p95, p99 bằng nội suy tuyến tính từ số đo từng yêu cầu, không làm tròn trước khi tính. Các phân vị của từng bước không cộng thành phân vị toàn yêu cầu.

## Phần 3 · Cấu hình và kết quả đo thực tế

Máy chạy Windows 11 build 26300, Intel Core i5-12500H với 12 nhân, 16 luồng và 15,71 GiB RAM khả dụng cho hệ điều hành. Locust 2.48.0 và API cùng chạy trên máy qua `127.0.0.1`. Redis 7.4.12 chạy trong Docker Desktop. API dùng Python 3.12.10, FastAPI 0.168.0, một tiến trình Uvicorn 0.57.0, Polars 1.44.2 và LightGBM 4.7.0. Mô hình dùng một luồng khi dự đoán và một khóa chung cho dự đoán cùng SHAP. Ghi Parquet nền được bật trong cả hai lần đo.

Mỗi người phát lại 2.100 giao dịch đầu Calibration. Trong đó, 100 yêu cầu đầu để khởi động và 2.000 yêu cầu tiếp theo để tính độ trễ. Tổng cộng **10.000 yêu cầu được đo** sau khi bỏ 500 yêu cầu khởi động. Không tính lần chạy thử và kiểm tra dịch vụ trên cổng 8000.

| Người dùng đồng thời | Tổng yêu cầu | Yêu cầu đo | Lỗi HTTP | Log khớp | Thời gian đo (giây) | Yêu cầu/giây |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2.100 | 2.000 | 0 | 2.100 | 20,753 | 96,37 |
| 4 | 8.400 | 8.000 | 0 | 8.400 | 43,406 | 184,31 |

### Độ trễ theo bước, đơn vị mili giây

| Phép đo | 1 người p50 | p95 | p99 | 4 người p50 | p95 | p99 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **HTTP toàn yêu cầu** | **9,870** | **13,141** | **16,213** | **20,935** | **26,748** | **34,498** |
| Kho đặc trưng, gồm Redis | 4,708 | 6,515 | 8,499 | 11,704 | 15,695 | 20,413 |
| Riêng Redis | 1,703 | 2,474 | 3,566 | 3,310 | 4,859 | 6,272 |
| Chờ mô hình | 0,001 | 0,002 | 0,003 | 0,609 | 4,111 | 5,771 |
| Chấm điểm và quyết định | 0,418 | 0,603 | 0,753 | 0,648 | 1,099 | 1,564 |
| Giải thích SHAP | 2,643 | 3,260 | 4,286 | 3,829 | 5,001 | 6,183 |

**Điểm cần chú ý.** Khi tăng từ một lên bốn người dùng, thông lượng tăng gần gấp đôi và p95 toàn yêu cầu cũng tăng khoảng gấp đôi. Kho đặc trưng có p95 cao nhất trong các bước đã đo. Riêng thời gian chờ khóa mô hình ở p95 tăng từ 0,002 lên 4,111 ms. Nếu tối ưu tiếp, nên đo riêng các phép biến đổi Polars trên từng dòng và thời gian giữ khóa khi tính SHAP.

Kết quả mô tả một lần chạy ở mỗi mức tải trên máy này. Không suy ra công suất tối đa hoặc độ trễ khi đi qua mạng ngoài. Thời gian HTTP bao gồm việc đưa log vào hàng đợi. Thời gian chờ ghi xong tệp nền được kiểm tra khi kết thúc, không tính vào thời gian phản hồi.

## Phần 4 · Kiểm tra và tái lập

[Kiểm thử nhật ký](../../tests/test_decision_log.py) bao gồm ghi từ nhiều luồng, lô chưa đầy, hết thời gian chờ, đầy hàng đợi và lỗi ghi đĩa. [Kiểm thử API](../../tests/test_api.py) kiểm tra dữ liệu ghi và các trường hợp bị từ chối. [Kiểm thử phép đo](../../tests/test_benchmark.py) kiểm tra việc ghép mã giao dịch và loại phần khởi động cho từng người dùng. Trên máy, cả 285 kiểm thử và các bước kiểm tra Ruff đều đạt. Đã tính lại các phân vị bằng Polars từ tệp Parquet và đối chiếu với số liệu Locust.

Dùng bộ tệp riêng đã chuẩn bị ở [Ngày 16](../day-16/README.md), gồm cả `data/interim/merged.parquet` và `calibration/decisions.parquet` trong Kaggle Output. Chạy từ thư mục gốc bằng PowerShell.

```powershell
uv sync --locked --group benchmark
docker compose up -d --wait redis
$env:FRAUD_REDIS_REQUIRED = "1"
uv run --locked pytest -q -W error
uv run --locked --group benchmark mingw32-make reproduce-day18
```

Trên Linux dùng `uv run --locked --group benchmark make reproduce-day18`. Không cần mở API trước khi đo. Chương trình tự khởi động máy chủ tạm, dừng sau khi hoàn tất và chỉ xóa vùng khóa thử của chính nó.

- `artifacts/day-18/README.md` và `benchmark.json` chứa kết quả tổng hợp mới nhất.
- `artifacts/day-18/runs/<mã lần chạy>/users-*/` giữ `client.parquet` và các tệp quyết định trong `log/` để kiểm tra lại. Dữ liệu từng giao dịch được giữ trên máy.
- Dịch vụ thường dùng cổng 8000 ghi riêng vào `artifacts/decision-log/`. Dừng Uvicorn bình thường để ghi nốt hàng đợi trước khi tắt Redis.
