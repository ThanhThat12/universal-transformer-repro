# Kết quả bài báo gốc (để so sánh)

## Bảng 1 – bAbI: lỗi trung bình % (số task thất bại > 5%), best of 10 runs

| Mô hình | 10K single | 10K joint | 1K single | 1K joint |
|---|---|---|---|---|
| Transformer | 15.2 (10) | 22.1 (12) | 21.8 (5) | 26.8 (14) |
| UT | 0.23 (0) | 0.47 (0) | 5.31 (5) | 8.50 (8) |
| UT + ACT | 0.21 (0) | 0.29 (0) | 4.55 (3) | 7.78 (5) |

UT + ACT trung bình 10 seed (Phụ lục E): 10K joint 1.12 ± 1.62; 1K joint 11.21 ± 6.65.
Ponder time: task 1 = 2.3 ± 0.8; task 2 = 3.1 ± 1.1; task 3 = 3.8 ± 2.2.

## Bảng 4 – Algorithmic (char-acc / seq-acc), train 40 → test 400

| Mô hình | Copy | Reverse | Addition |
|---|---|---|---|
| LSTM | 0.45 / 0.09 | 0.66 / 0.11 | 0.08 / 0.00 |
| Transformer | 0.53 / 0.03 | 0.13 / 0.06 | 0.07 / 0.00 |
| UT | 0.91 / 0.35 | 0.96 / 0.46 | 0.34 / 0.02 |

## Bảng 5–6 – Learning to Execute (char-acc / seq-acc)

| Mô hình | Copy | Double | Reverse | Program | Control | Addition |
|---|---|---|---|---|---|---|
| LSTM | 0.78 / 0.11 | 0.51 / 0.047 | 0.91 / 0.32 | 0.53 / 0.12 | 0.68 / 0.21 | 0.83 / 0.11 |
| Transformer | 0.98 / 0.63 | 0.94 / 0.55 | 0.81 / 0.26 | 0.71 / 0.29 | 0.93 / 0.66 | 1.0 / 1.0 |
| UT | 1.0 / 1.0 | 1.0 / 1.0 | 1.0 / 1.0 | 0.89 / 0.63 | 1.0 / 1.0 | 1.0 / 1.0 |
