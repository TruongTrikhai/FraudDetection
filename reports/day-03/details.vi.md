# Ngày 3 · Độ tin cậy của UID

[Trang dự án](../../README.md) · [Phân tập Ngày 2](../day-02/README.md)

**Kết luận.** Có thể dùng UID để nhóm lịch sử giao dịch với các giới hạn dưới đây. Trong Train và Calibration, **88,45% giao dịch** có đủ thông tin tạo khóa. Trong các UID xuất hiện nhiều lần, **3,96%** có ít nhất một thuộc tính thẻ hoặc địa chỉ thay đổi. Dữ liệu thiếu mã khách hàng chuẩn nên chưa thể đo xác suất nhóm đúng người.

## Cách tạo UID

[Hàm `with_uid`](../../src/fraud_detection/uid.py) ghép ba thành phần bằng ký tự `|` để tránh nhập nhằng giữa các mã có độ dài khác nhau.

```text
uid = card1 | addr1 | (TransactionDT // 86400 - D1)
```

Phép chia lấy phần nguyên theo ngày được thực hiện trước khi trừ `D1`. Chênh lệch ngày âm vẫn hợp lệ. Các mã dạng số thực nguyên được chuẩn hóa về số nguyên. Hàm báo lỗi khi giá trị có phần lẻ để tránh gộp nhầm do làm tròn.

Thiếu một trong ba thành phần thì giữ giao dịch và đặt `uid = null`. Khi tính lịch sử, phải loại khóa trống khỏi phép nhóm và xem từng giao dịch thiếu UID là chưa có lịch sử theo khóa này.

## Kiểm tra rò rỉ

[Kiểm thử UID](../../tests/test_uid.py) đã đạt với dữ liệu giả lập tại ranh giới ngày, giá trị âm, mã dễ nhầm khi nối chuỗi và trường bị thiếu. [Kiểm thử rò rỉ](../../tests/test_leakage.py) xác nhận UID của giao dịch cũ không thay đổi khi thêm hoặc sửa dữ liệu tương lai, đảo thứ tự đầu vào hay thay đổi nhãn.

Chạy lại bằng `uv run --locked pytest -q tests/test_uid.py tests/test_leakage.py`. Kiểm thử hiện chỉ bao phủ UID. Các đặc trưng theo cửa sổ thời gian sẽ cần kiểm thử riêng khi được triển khai.

## Độ phủ trên dữ liệu thật

Các số liệu dưới đây được tạo bằng `make reproduce` từ dữ liệu IEEE-CIS. UID được tạo riêng cho từng dòng. Chỉ dùng Train và Calibration để khảo sát chất lượng. Các cột dùng cho Ngày 3 không bao gồm nhãn `isFraud`.

| Phạm vi | Giao dịch | Có UID | Độ phủ | UID riêng biệt | UID xuất hiện nhiều lần |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 413.378 | 365.619 | 88,45% | 151.401 | 62.024 |
| Calibration | 59.054 | 52.253 | 88,48% | 31.171 | 9.867 |
| Gộp hai tập | 472.432 | 417.872 | 88,45% | 167.111 | 69.057 |

Trong 54.560 giao dịch thiếu khóa, 53.761 dòng thiếu `addr1` và 936 dòng thiếu `D1`. Một dòng có thể thiếu cả hai. Có **27.609 giao dịch Calibration (46,75%)** dùng UID đã gặp ở Train. Tỷ lệ này dùng mẫu số là toàn bộ giao dịch Calibration, kể cả dòng thiếu khóa.

## Phân phối số giao dịch trên mỗi UID

Gộp hai tập và đếm mỗi UID một lần, kể cả khi UID xuất hiện ở cả hai tập. Trung vị là 1 giao dịch, P90 là 5, P95 là 8, P99 là 18 và tối đa là 361.

| Giao dịch mỗi UID | Số UID | Tỷ trọng UID | Số giao dịch |
| --- | ---: | ---: | ---: |
| 1 | 98.054 | 58,68% | 98.054 |
| 2 | 27.688 | 16,57% | 55.376 |
| 3–5 | 25.873 | 15,48% | 95.782 |
| 6–10 | 10.376 | 6,21% | 77.166 |
| 11–20 | 3.988 | 2,39% | 55.925 |
| 21–50 | 1.056 | 0,63% | 29.473 |
| Từ 51 | 76 | 0,05% | 6.096 |

## Mức nhất quán của thẻ và địa chỉ

[Mã kiểm tra](../../src/fraud_detection/uid_quality.py) chỉ tính các giá trị quan sát được. Mỗi cột có hai mẫu số để phân biệt mức phổ biến trên mọi UID với tỷ lệ trên UID có đủ dữ liệu đối chiếu. Một UID có thể đối chiếu nếu có ít nhất hai giao dịch cùng ghi nhận cột đó.

| Cột | UID có thể đối chiếu | UID có nhiều giá trị | Trên mọi UID | Trên UID có thể đối chiếu |
| --- | ---: | ---: | ---: | ---: |
| card2 | 67.964 | 502 | 0,30% | 0,74% |
| card3 | 68.970 | 15 | 0,01% | 0,02% |
| card4 | 68.970 | 0 | 0,00% | 0,00% |
| card5 | 68.610 | 2.181 | 1,31% | 3,18% |
| card6 | 68.970 | 100 | 0,06% | 0,14% |
| addr1 | 69.057 | 0 | 0,00% | 0,00% |
| addr2 | 69.057 | 23 | 0,01% | 0,03% |

Sau khi loại trùng giữa các cột, **2.736 UID** có ít nhất một thuộc tính thay đổi. Con số này tương ứng **1,64% trên mọi UID**, hay **3,96% trên UID lặp**. Các UID đó bao phủ 17.266 giao dịch, tương đương 4,13% giao dịch có khóa. Đã đối chiếu độc lập từng khóa, mẫu số từng cột và phép đếm loại trùng bằng tập hợp Python.

## Giới hạn khi tạo đặc trưng

- `addr1` nằm trong công thức nên luôn nhất quán theo định nghĩa. Việc một người đổi địa chỉ cũng có thể làm lịch sử bị tách thành nhiều khóa.
- `card5` thay đổi thường xuyên nhất trong các cột đã đo. Thay đổi thuộc tính có thể phản ánh gộp nhầm hoặc thông tin thay đổi theo thời gian. Chưa có cơ sở quy toàn bộ trường hợp này thành lỗi định danh.
- UID chỉ xuất hiện một lần chiếm 58,68%. Các giao dịch này không có lịch sử theo UID trong giai đoạn khảo sát. Khi tính đặc trưng, chỉ truy vấn giao dịch ở thời điểm sớm hơn. Không dùng tổng số lần xuất hiện hoặc cờ thay đổi thuộc tính tính trên toàn giai đoạn làm đầu vào mô hình.

## Chạy lại và đối chiếu

Từ thư mục gốc trên nhánh hiện tại, dùng `uv run --locked make reproduce-day03` hoặc `uv run --locked mingw32-make reproduce-day03` trên Windows dùng MinGW. Lệnh dùng lại `data/interim/merged.parquet` nếu mã băm khớp. Trong phiên mới, [notebook 02_uid_quality](../../notebooks/02_uid_quality.ipynb) chạy từ hai CSV theo [hướng dẫn Kaggle](../../notebooks/README.md).

- `data/interim/uid_index.parquet` có một dòng cho mỗi giao dịch, kể cả khi UID trống. Ghép bằng cả `TransactionID` và `TransactionDT`. SHA-256 của tệp là `4c9b2345bc3f96ca2d6a181c900cc4d23813781b84bb39eea468e1346b3b8fd1`.
- `artifacts/day-03/README.md` và `artifacts/day-03/uid_quality.json` chứa báo cáo lần chạy trên máy. Kaggle ghi các tệp này vào thư mục Output và thêm `uid_quality.png`.
- Kiểm tra hai mã băm đầu vào trong JSON với Ngày 1 và Ngày 2. So sánh mã băm UID và các thống kê chưa làm tròn giữa hai môi trường.
