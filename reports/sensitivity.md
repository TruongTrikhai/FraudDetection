# Ngày 12 · Độ nhạy của chi phí xác thực bổ sung

**STEP_UP là mô phỏng.** IEEE-CIS có nhãn gian lận nhưng không cho biết khách có hoàn thành xác thực hay giao dịch gian lận có bị ngăn lại. Các khoản dưới đây tính theo USD với tham số giả định.

M4 có chi phí thấp hơn M3 ở **27/27 kịch bản** khi tính lại hành động và **27/27 kịch bản** khi giữ nguyên hành động cơ sở. Có 27/27 khoảng bootstrap của chênh lệch khi tính lại nằm hoàn toàn trên 0.

## 1. Cách chọn và chấm hành động

Chạy trên 35.433 giao dịch ngoài mẫu của Calibration, gồm 1.276 ca gian lận. M2 dùng ngưỡng chọn trên 23.621 dòng đầu riêng cho từng cặp phí và tỷ lệ. M3 dùng ngưỡng theo số tiền. M4 bổ sung xác thực. Cả ba nhận cùng xác suất Platt của từng giao dịch.

Gọi A là số tiền, F = phí cố định + tỷ lệ × A, L = 1,00 × A là chi phí bỏ lọt. Cơ sở dùng phí chặn nhầm 5,00 USD cộng 15% số tiền, phí xác thực c = 1,00 USD, tỷ lệ ngăn gian lận r = 70% và tỷ lệ bỏ giao dịch hợp lệ a = 5%.

| Hành động | Khi quyết định theo xác suất p | Khi chấm giao dịch gian lận | Khi chấm giao dịch hợp lệ |
| --- | --- | --- | --- |
| APPROVE | p × L | L | 0 |
| BLOCK | (1 − p) × F | 0 | F |
| STEP_UP | c + p × (1 − r) × L + (1 − p) × a × F | c + (1 − r) × L | c + a × F |

M4 chỉ yêu cầu xác thực khi rẻ hơn cả hai hành động trực tiếp. Nhãn chỉ được dùng khi chấm các quyết định đã chọn. Chi phí xác thực là kỳ vọng theo nhãn, không sinh ngẫu nhiên kết quả giả để tính thành tích.

## 2. Kịch bản cơ sở

M2 ở ngưỡng 16,2701% tốn 120.581,51 USD. M3 tốn 119.549,51 USD và M4 tốn 74.848,81 USD. **M3 trừ M4 bằng 44.700,70 USD**. Khoảng bootstrap 95% từ 31.156,55 đến 57.474,69 USD.

M4 duyệt 30.198, chặn 677 và xác thực 4.558 giao dịch (12,86%). Nhóm xác thực có 462 nhãn gian lận và 4.096 nhãn hợp lệ.

| Thành phần chi phí M4 | USD |
| --- | ---: |
| Bỏ lọt khi duyệt trực tiếp | 20.694,20 |
| Chặn nhầm trực tiếp | 5.625,17 |
| Phí xác thực | 4.558,00 |
| Gian lận qua được xác thực, mô phỏng | 33.433,43 |
| Khách hợp lệ bỏ giao dịch, mô phỏng | 10.538,01 |

| Lượt | Giao dịch | Xác thực | M3 | M4 | M3 − M4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 11.811 | 1.473 | 37.710,78 | 23.984,88 | 13.725,90 |
| 2 | 11.811 | 1.527 | 42.455,98 | 29.376,04 | 13.079,94 |
| 3 | 11.811 | 1.558 | 39.382,75 | 21.487,88 | 17.894,86 |

## 3. Khi nào kết luận thay đổi?

Giữ nguyên các giao dịch đã chọn để xác thực và các giả định khác, M4 rẻ hơn M3 khi r vượt **29,89%**. Dưới mốc này M3 rẻ hơn.
Nếu chỉ tăng tỷ lệ khách hợp lệ bỏ giao dịch, hai cách có cùng chi phí khi a bằng **26,21%**.
Nếu chỉ thay phí mỗi lần xác thực, điểm hòa vốn với M3 là **10,81 USD**. Các mốc tính trên nhóm đã chọn, không dùng để chọn lại tham số.

![Chênh lệch chi phí của 27 kịch bản](sensitivity.png)

## 4. Bảng độ nhạy

Cột Δ bằng M3 trừ M4 khi cả hai tính lại hành động theo từng kịch bản. Cột Δ giữ nguyên dùng hành động đã chọn ở kịch bản cơ sở, chỉ thay chi phí và hiệu quả xác thực khi chấm. Số dương nghĩa là M4 rẻ hơn. Các giao dịch, điểm Platt, phí xác thực và tỷ lệ khách bỏ cuộc giữ nguyên.

| Phí | Tỷ lệ | r | Xác thực | M2 | M3 | M4 | Δ | Khoảng bootstrap 95% của Δ | Δ giữ nguyên |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 10% | 50% | 3.752 | 96.015,63 | 97.239,59 | 83.819,01 | 13.420,58 | [7.270,30 đến 20.673,42] | 19.754,46 |
| 2 | 10% | 70% | 5.435 | 96.015,63 | 97.239,59 | 68.925,89 | 28.313,70 | [20.319,85 đến 37.221,29] | 42.043,41 |
| 2 | 10% | 90% | 7.012 | 96.015,63 | 97.239,59 | 46.288,58 | 50.951,01 | [40.034,93 đến 62.944,06] | 64.332,36 |
| 2 | 15% | 50% | 3.345 | 112.569,42 | 116.983,51 | 94.250,09 | 22.733,41 | [14.949,59 đến 29.548,93] | 21.994,15 |
| 2 | 15% | 70% | 4.724 | 112.569,42 | 116.983,51 | 73.915,13 | 43.068,38 | [29.772,83 đến 55.782,35] | 44.283,10 |
| 2 | 15% | 90% | 6.127 | 112.569,42 | 116.983,51 | 51.896,06 | 65.087,45 | [48.652,58 đến 81.145,83] | 66.572,05 |
| 2 | 20% | 50% | 2.976 | 127.337,26 | 125.405,67 | 99.680,14 | 25.725,53 | [15.800,61 đến 35.360,39] | 24.233,84 |
| 2 | 20% | 70% | 4.234 | 127.337,26 | 125.405,67 | 78.695,36 | 46.710,31 | [31.966,41 đến 62.269,30] | 46.522,79 |
| 2 | 20% | 90% | 5.451 | 127.337,26 | 125.405,67 | 55.189,72 | 70.215,95 | [51.537,13 đến 89.220,31] | 68.811,74 |
| 5 | 10% | 50% | 3.671 | 99.894,63 | 100.446,84 | 86.207,55 | 14.239,30 | [8.394,17 đến 21.027,79] | 20.172,06 |
| 5 | 10% | 70% | 5.209 | 99.894,63 | 100.446,84 | 70.457,56 | 29.989,29 | [21.891,72 đến 38.745,82] | 42.461,01 |
| 5 | 10% | 90% | 6.674 | 99.894,63 | 100.446,84 | 47.718,03 | 52.728,82 | [41.448,47 đến 64.890,24] | 64.749,96 |
| 5 | 15% | 50% | 3.215 | 120.581,51 | 119.549,51 | 96.179,54 | 23.369,97 | [15.545,62 đến 30.229,39] | 22.411,75 |
| 5 | 15% | 70% | 4.558 | 120.581,51 | 119.549,51 | 74.848,81 | 44.700,70 | [31.156,55 đến 57.474,69] | 44.700,70 |
| 5 | 15% | 90% | 5.876 | 120.581,51 | 119.549,51 | 53.066,44 | 66.483,07 | [49.953,24 đến 82.718,03] | 66.989,65 |
| 5 | 20% | 50% | 2.887 | 128.726,26 | 127.839,32 | 100.289,98 | 27.549,33 | [17.174,44 đến 38.001,11] | 24.651,44 |
| 5 | 20% | 70% | 4.073 | 128.726,26 | 127.839,32 | 80.301,36 | 47.537,96 | [32.001,24 đến 64.266,39] | 46.940,39 |
| 5 | 20% | 90% | 5.256 | 128.726,26 | 127.839,32 | 56.399,05 | 71.440,27 | [51.945,32 đến 91.820,68] | 69.229,34 |
| 10 | 10% | 50% | 3.422 | 109.867,80 | 109.226,95 | 89.072,78 | 20.154,17 | [13.860,22 đến 26.396,68] | 20.868,06 |
| 10 | 10% | 70% | 4.824 | 109.867,80 | 109.226,95 | 72.881,58 | 36.345,37 | [27.128,50 đến 45.197,37] | 43.157,01 |
| 10 | 10% | 90% | 6.205 | 109.867,80 | 109.226,95 | 50.178,07 | 59.048,87 | [45.673,76 đến 72.336,33] | 65.445,96 |
| 10 | 15% | 50% | 3.037 | 123.376,51 | 122.469,51 | 98.465,63 | 24.003,87 | [16.355,53 đến 30.912,24] | 23.107,75 |
| 10 | 15% | 70% | 4.250 | 123.376,51 | 122.469,51 | 77.040,03 | 45.429,48 | [31.933,66 đến 58.447,81] | 45.396,70 |
| 10 | 15% | 90% | 5.482 | 123.376,51 | 122.469,51 | 54.901,09 | 67.568,42 | [50.487,34 đến 84.491,53] | 67.685,65 |
| 10 | 20% | 50% | 2.734 | 131.041,26 | 130.840,34 | 101.895,22 | 28.945,12 | [18.348,37 đến 39.521,69] | 25.347,44 |
| 10 | 20% | 70% | 3.823 | 131.041,26 | 130.840,34 | 81.650,44 | 49.189,90 | [33.432,89 đến 65.458,62] | 47.636,39 |
| 10 | 20% | 90% | 4.943 | 131.041,26 | 130.840,34 | 57.633,31 | 73.207,03 | [52.640,20 đến 94.269,60] | 69.925,34 |

## 5. Giới hạn

Bootstrap cặp dùng 5.000 lần lấy mẫu trên 14 khối 24 giờ với seed 42. Mỗi khoảng áp dụng riêng cho một kịch bản, giữ cố định mô hình và tham số mô phỏng. Các kịch bản dùng lại cùng dữ liệu. Số kịch bản có lợi không cho biết xác suất thành công khi triển khai.

Platt được chọn theo Brier trên cùng Calibration. Giả định có nhãn của các khối trước khi học Platt, chưa phản ánh độ trễ nhãn 30 ngày. Chưa đánh giá Test. Chưa quan sát hiệu quả xác thực, khả năng xử lý hay chi phí thực tế. Không suy ra số gian lận thực sự đã ngăn từ bảng này.
