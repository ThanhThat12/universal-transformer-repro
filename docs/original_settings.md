# Cấu hình gốc (từ mã tensor2tensor của tác giả)

Bài báo hầu như không ghi siêu tham số; các giá trị dưới đây lấy từ `tensor2tensor` (`universal_transformer_tiny`).

| Siêu tham số | Giá trị gốc |
|---|---|
| d_model / d_ff / số head | 128 / 512 / 4 |
| Số bước lặp T | 8 |
| Transformer baseline | 2 lớp, cùng kích thước (`transformer_tiny`) |
| Dropout | 0.1 |
| Chuẩn hoá | Pre-norm (bài báo viết post-norm) |
| Step embedding | Học được (bài báo mô tả sinusoid) |
| Optimizer | Adam β1 = 0.9, β2 = 0.997, ε = 1e-9 |
| Learning rate | 2.0 · min(1, step/8000) · max(step, 8000)^-0.5 · d_model^-0.5 |
| Label smoothing | 0.1 |
| Batch | 4096 token |
| Số bước huấn luyện | 250 000 (mặc định) |
| ACT | ngưỡng 0.99, bias halting 1.0, hệ số ponder τ = 0.01, max steps mặc định 4 (mâu thuẫn ponder 3.8 ± 2.2 của bài báo) |

## Dữ liệu
- **bAbI:** 20 tác vụ, bản 1K và 10K; bài báo: 10 lần chạy, chọn mô hình tốt nhất theo validation. Mã công khai nối câu hỏi + câu chuyện thành chuỗi từ; bài báo mô tả mã hoá theo từng câu (positional mask).
- **Copy/Reverse/Addition:** train 100K, độ dài ~U[1, 40]; test 10K, độ dài ~U[1, 400]; phép cộng little-endian; random position offset khi train.
- **LTE:** không có trong tensor2tensor, phải tự sinh theo Zaremba & Sutskever (2015).
