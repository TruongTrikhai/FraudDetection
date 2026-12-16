# Ngày 21 · Phát lại giao dịch và dashboard Streamlit

[Trang dự án](../../README.md) · [Kết quả đã khóa](../day-13/README.md) · [SHAP](../day-17/README.md) · [Drift](../day-19/README.md)

**Kết quả ngày 16/12/2026.** Đã phát lại đủ 118.108 giao dịch qua 462 yêu cầu HTTP. Cả 118.108 dòng đều khớp với phiên Kaggle 21. [Số liệu tổng hợp](summary.json)

| Hành động M4 | Số giao dịch |
| --- | ---: |
| Duyệt | 97.913 |
| Xác thực | 17.629 |
| Chặn | 2.566 |

## Phần 1 · Phát lại qua FastAPI

[Trình mô phỏng](../../src/stream_simulator.py) khởi động một phiên FastAPI riêng trên cổng tạm của `127.0.0.1`. Phiên này có thêm [đường dẫn POST /replay](../../app/replay.py). API chấm điểm thông thường vẫn dùng `/score`. Tách hai luồng giúp giữ nguyên lần đánh giá Test duy nhất của Ngày 13.

1. Kiểm tra SHA-256 của cấu hình, dữ liệu ghép và `actions.parquet` từ phiên Kaggle 21. Đối chiếu khóa với tập Test đã chia, so số tiền và kiểm tra từng hành động bằng xác suất Platt đã lưu cùng quy tắc M4. Không đọc cột `isFraud` hoặc tệp chứa thiệt hại theo nhãn.
2. Gửi các lô nối tiếp theo `TransactionDT`, rồi `TransactionID`. Mỗi sự kiện qua HTTP chỉ chứa hai khóa và số tiền. Giá trị tiền Float32 được chuyển sang Float64 trước khi mã hóa JSON để giữ đúng số đã lưu.
3. API xác nhận toàn bộ lô đúng với các giao dịch kế tiếp trước khi cập nhật Redis. Luồng dùng vùng khóa riêng bắt đầu từ đầu Test. Số giao dịch cùng UID trong giờ trước chỉ phản ánh phần lịch sử đã phát. Mô hình đã khóa không dùng lịch sử Redis.
4. API ghi theo lô vào SQLite cục bộ. Chỉ chuyển sang lô kế tiếp sau khi xác nhận đúng số lượng và vị trí. Nếu mất phản hồi hoặc xảy ra lỗi sau khi cập nhật Redis, dừng phiên, không tự gửi lại. Lần chạy mới có vùng khóa và tệp riêng.
5. Khi kết thúc, đối chiếu từng giao dịch, số tiền, điểm thô, xác suất sau Platt, quyết định và tình trạng giải thích với nguồn. Redis chỉ dọn vùng khóa tạm của phiên đó. Dashboard có thể tiếp tục đọc bản phát lại sau khi API tạm dừng.

Lần chạy thử `make reproduce-day21 LIMIT=500 REPORT_DIR=artifacts/day-21-smoke` khớp 500 giao dịch, gồm 398 duyệt, 88 xác thực và 14 chặn. Cả 14 trường hợp chặn đều có SHAP.

## Phần 2 · Giải thích các giao dịch bị chặn

Với cả 2.566 giao dịch đã bị M4 chặn, dùng bộ mã hóa và mô hình LightGBM đã xác minh của Ngày 13. Chỉ gọi `pred_contrib=True` trên các dòng này. Kiểm tra giá trị nền cộng toàn bộ đóng góp khớp log-odds suy ra từ xác suất thô đã lưu với sai số tuyệt đối dưới 10⁻⁹. Không dự đoán lại xác suất.

Dashboard hiển thị tối đa ba đóng góp dương lớn nhất, giá trị nền và tổng có dấu của các cột còn lại. SHAP giải thích điểm trước Platt. Hành động còn phụ thuộc xác suất sau Platt, số tiền và chi phí dự kiến. Một đóng góp dương không chứng minh có gian lận.

## Phần 3 · Dùng dashboard

Mở [Streamlit trên máy](http://127.0.0.1:8501) khi dịch vụ đang chạy. Nếu phiên đã hoàn tất, chọn **Phát lại** để bắt đầu từ đầu. Các nút điều khiển chỉ di chuyển vị trí xem trong trình duyệt. API không nhận thêm yêu cầu từ thao tác này.

| Tab | Cách dùng |
| --- | --- |
| Luồng giao dịch | Chọn tốc độ 10, 100, 500 hoặc 2.000 giao dịch mỗi giây. Tạm dừng, quay về đầu hoặc chuyển đến lô mới nhất. Biểu đồ có tối đa 500 giao dịch gần nhất. Bảng hiển thị 20 giao dịch gần nhất khớp bộ lọc. |
| SHAP | Chọn một giao dịch bị chặn trong đoạn đã phát theo số thứ tự. Xem đóng góp, điểm thô, xác suất Platt và ba chi phí kỳ vọng. |
| Ma trận chi phí | Thay đổi phí cố định và tỷ lệ chặn nhầm, tỷ lệ mất tiền do bỏ lọt, phí xác thực, hiệu quả xác thực và tỷ lệ bỏ giao dịch. Xem số quyết định thay đổi và chi phí dự kiến, sau đó chọn **Khôi phục cấu hình M4**. |
| Drift | Xem PSI số tiền trên phần Test đã phát so với Train. Bên dưới là báo cáo lịch sử 431 cột của Calibration từ Ngày 19, có lọc theo tuần, tên cột và cảnh báo. |

Ảnh dưới đây dùng **1.200 giao dịch giả lập** với điểm và đóng góp minh họa để bảo vệ dữ liệu gốc. Số liệu kiểm tra trên luồng thật nằm ở đầu báo cáo.

![Giao diện phát lại với dữ liệu minh họa](preview.png)

### Cách đọc kết quả mô phỏng

[Bộ tính chi phí](../../app/playback.py) gọi lại cùng [quy tắc M4](../../app/decision_engine.py). Hai phương án đều dùng xác suất Platt đã lưu và cùng bộ chi phí đang chọn. Một phương án giữ hành động ban đầu, phương án còn lại chọn lại hành động cho từng giao dịch. Kết quả là chi phí kỳ vọng theo giả định. Không thể suy ra mức tiết kiệm thực tế khi chưa có kết quả xác thực và nhãn. Các thanh trượt không ghi vào cấu hình, mô hình hay kết quả đã khóa.

Biểu đồ số tiền dùng ranh giới phân vị chỉ học từ Train, theo cách chia nhóm Ngày 19. PSI được tính lại từ số giao dịch đã phát và cảnh báo nếu lớn hơn 0,2. Khi mới phát vài dòng, nhóm trống có thể khiến PSI dao động mạnh. Bảng Evidently của Calibration giữ nguyên khi thay đổi vị trí phát.

## Phần 4 · Tái lập trên máy

Từ thư mục gốc, dùng Python 3.12, uv, GNU Make và Docker Desktop. Cần `data/interim/merged.parquet` cùng các tệp riêng `actions.parquet`, `encoder.json`, `lightgbm.txt`, `calibrator.json` và `config.yaml` trong `artifacts/kaggle/output-v21/`.

```bash
docker compose up -d --wait redis
make reproduce-day21
make dashboard
```

Windows có thể thay `make` bằng `mingw32-make`. Nếu đã có bản ghi phiên hoàn chỉnh, chỉ cần `make dashboard`. Để quan sát lúc API nhận lô mới, mở dashboard trước rồi chạy trình mô phỏng ở cửa sổ thứ hai. Ví dụ sau giới hạn 1.000 giao dịch đầu, gửi theo nhịp 50 giao dịch mỗi giây với 10 giao dịch mỗi lô, lưu riêng khỏi phiên đầy đủ.

```bash
make dashboard REPORT_DIR=artifacts/day-21-short
make reproduce-day21 LIMIT=1000 RATE=50 BATCH_SIZE=10 REPORT_DIR=artifacts/day-21-short
```

Mặc định gửi nhanh nhất có thể, tối đa 256 giao dịch mỗi lô. `RATE` điều khiển nhịp gửi lô HTTP, còn tốc độ trên dashboard chỉ điều khiển cách hiển thị. `current.txt` trỏ đến tệp SQLite riêng của phiên mới nhất. Nếu phiên lỗi, cần bắt đầu phiên mới. Dashboard hiển thị những lô đã ghi và cảnh báo khi trạng thái là lỗi.

SQLite chứa dữ liệu từng giao dịch và phải được giữ riêng. Dashboard chỉ đọc, hiển thị số thứ tự thay cho mã giao dịch thật. Máy chủ chỉ lắng nghe trên địa chỉ nội bộ. Chưa triển khai dịch vụ công khai.

## Phần 5 · Kiểm tra

```bash
uv run --locked --group dashboard pytest -q tests/test_day21.py
uv run --project monitoring --locked python -m pytest -c monitoring/pyproject.toml monitoring/tests
```

- [Kiểm thử Ngày 21](../../tests/test_day21.py) kiểm tra lô trùng, sai thứ tự, giao dịch cùng giây, nhãn bị gửi nhầm, số tiền Float32, lỗi giữa lô, SHA-256, SHAP, chi phí, PSI và việc dashboard chỉ đọc dữ liệu.
- Đã đối chiếu cả 2.566 giải thích bằng cách chuyển tổng log-odds về xác suất thô. Tất cả khớp trong sai số tuyệt đối dưới 10⁻¹². Ở cấu hình gốc, cả 118.108 hành động mô phỏng đều trùng M4.
- Đã kiểm tra trên Chrome ở chiều rộng 1.400 và 390 px. Thử phát lại, tạm dừng, chọn giao dịch, thay đổi và khôi phục chi phí, đổi tuần và tìm cột. Một phiên giả lập riêng kiểm tra dashboard tự nhận dữ liệu từ trạng thái chờ đến lô đầu và lúc kết thúc.
- Trên máy có 308 kiểm thử dự án và 14 kiểm thử Evidently đạt. Môi trường Evidently vẫn có 10 cảnh báo về API thư viện phụ thuộc sắp ngừng hỗ trợ.
