# Kết quả trên Test theo thời gian

**Chi phí mô phỏng M4 thấp hơn B2 162.636,81 USD.** Khoảng bootstrap 95% của B2 trừ M4 là [142.526,60 đến 183.373,93] USD. Kết quả phụ thuộc giả định xác thực.

Cả tám chính sách dùng chung 118.108 giao dịch, gồm 4.064 nhãn gian lận. Mã hóa trên Train, ngưỡng và tham số chọn trước khi chấm Test.

## Chi phí và chênh lệch theo cặp

Đơn vị USD. Khoảng 95% của chi phí phản ánh biến động của từng chính sách. Chênh lệch dương nghĩa là tiết kiệm so với B2. Trên cùng các khối bootstrap, B2 trừ chính nó luôn bằng 0.

| Mã | Chính sách | Chi phí | Khoảng 95% của chi phí | B2 trừ chi phí | Khoảng 95% của chênh lệch |
| --- | --- | ---: | ---: | ---: | ---: |
| B0 | XGBoost | 465.255,10 | [414.364,21 đến 519.333,42] | −27.498,08 | [−59.123,05 đến 1.725,54] |
| B1 | LightGBM | 475.688,57 | [422.959,13 đến 530.741,13] | −37.931,55 | [−72.270,65 đến −6.586,87] |
| B2 | LightGBM, ngưỡng tối ưu | 437.757,02 | [403.221,76 đến 473.182,66] | 0,00 | [0,00 đến 0,00] |
| M0 | LightGBM tinh chỉnh | 480.400,32 | [430.966,01 đến 532.276,44] | −42.643,30 | [−73.795,11 đến −12.576,48] |
| M1 | M0, ngưỡng tối ưu | 445.153,38 | [412.669,55 đến 479.500,89] | −7.396,36 | [−21.733,17 đến 8.399,44] |
| M2 | Platt, ngưỡng cố định | 417.674,28 | [380.951,05 đến 457.087,45] | 20.082,74 | [5.302,60 đến 34.065,00] |
| M3 | Ngưỡng động | 416.961,20 | [382.972,87 đến 452.780,16] | 20.795,82 | [9.362,66 đến 32.105,32] |
| M4 | Xác thực mô phỏng | 275.120,21 | [254.949,96 đến 296.114,28] | 162.636,81 | [142.526,60 đến 183.373,93] |

![Chi phí và khoảng bootstrap](ablation.png)

## Chất lượng xác suất

Các chính sách dùng chung điểm có cùng chỉ số xếp hạng. Recall ở FPR ≤ 1% là chỉ số mô tả đường ROC. Không dùng điểm cắt đó để chọn hành động.

| Điểm | PR-AUC | AP | Brier | Recall khi FPR ≤ 1% | FPR tại điểm đó |
| --- | ---: | ---: | ---: | ---: | ---: |
| B0 | 0,461342 | 0,461409 | 0,024676 | 38,48% | 1,00% |
| B1, B2 | 0,495468 | 0,495516 | 0,023262 | 41,66% | 1,00% |
| M0, M1 | 0,509266 | 0,509308 | 0,022758 | 42,08% | 1,00% |
| M2, M3, M4 | 0,509266 | 0,509308 | 0,023089 | 42,08% | 1,00% |

## Hành động tại ngưỡng đã khóa

| Mã | Duyệt | Chặn | Xác thực | Chặn đúng | Chặn nhầm | Duyệt nhầm | Recall | FPR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B0 | 116.028 | 2.080 | 0 | 1.367 | 713 | 2.697 | 33,64% | 0,63% |
| B1 | 116.208 | 1.900 | 0 | 1.342 | 558 | 2.722 | 33,02% | 0,49% |
| B2 | 112.030 | 6.078 | 0 | 2.220 | 3.858 | 1.844 | 54,63% | 3,38% |
| M0 | 116.349 | 1.759 | 0 | 1.335 | 424 | 2.729 | 32,85% | 0,37% |
| M1 | 110.242 | 7.866 | 0 | 2.500 | 5.366 | 1.564 | 61,52% | 4,71% |
| M2 | 112.892 | 5.216 | 0 | 2.147 | 3.069 | 1.917 | 52,83% | 2,69% |
| M3 | 113.293 | 4.815 | 0 | 2.071 | 2.744 | 1.993 | 50,96% | 2,41% |
| M4 | 97.913 | 2.566 | 17.629 | 1.624 | 942 | 965 | — | — |

M4 yêu cầu xác thực 14,93% giao dịch. Trong nhóm này có 1.475 nhãn gian lận và 16.154 nhãn hợp lệ. Các cột chặn đúng, chặn nhầm và duyệt nhầm chỉ tính hành động trực tiếp. Không có kết quả xác thực để đo Recall hoặc FPR cuối cùng của M4.

## Phân rã chênh lệch

| So sánh | Chi phí bên trái trừ bên phải (USD) | Khoảng 95% (USD) |
| --- | ---: | ---: |
| B1-B2 | 37.931,55 | [6.586,87 đến 72.270,65] |
| B1-M0 | −4.711,75 | [−21.435,24 đến 12.053,02] |
| B2-M1 | −7.396,36 | [−21.733,17 đến 8.399,44] |
| M0-M1 | 35.246,94 | [1.601,38 đến 71.540,63] |
| M1-M2 | 27.479,10 | [7.161,73 đến 44.176,97] |
| M2-M3 | 713,08 | [−9.787,41 đến 13.029,69] |
| M3-M4 | 141.840,99 | [120.720,13 đến 163.589,10] |

Bootstrap dùng 5.000 lần lấy mẫu từ 42 khối 24 giờ, seed 42. Mỗi cặp dùng cùng các khối và được quy về số giao dịch gốc. Khoảng tính riêng cho từng so sánh, giữ nguyên mô hình và giả định chi phí.

STEP_UP là mô phỏng với 1 USD cho mỗi lượt, ngăn 70% giao dịch gian lận và khiến 5% khách hợp lệ trong nhóm xác thực bỏ giao dịch. Không có quan sát về hiệu quả xác thực thực tế. Không quy riêng thay đổi từ M1 sang M2 cho Platt vì cả ngưỡng cũng thay đổi.
