# Hướng dẫn cho Thật: tái lập E2, Copy / Reverse / Addition

**Nhánh:** `that` · **Notebook:** `notebooks/that_algorithmic.ipynb` · **Bảng gốc:** Bảng 4

Notebook đã có đủ dữ liệu, mô hình (Transformer, UT, UT+ACT, LSTM), huấn luyện, đánh giá, bảng so sánh với bài gốc và hình. Bạn chỉ cần **sửa ô Cấu hình rồi chạy**.

---

## Bước 1: Lấy mã (1 lần)

```bash
git clone https://github.com/ThanhThat12/universal-transformer-repro.git
cd universal-transformer-repro
git checkout that
```

## Bước 2: Chạy thử (QUICK, khoảng 3–5 phút)

1. Kaggle → **New Notebook → File → Import Notebook** → chọn `notebooks/that_algorithmic.ipynb`.
2. **Settings:** Accelerator = **GPU T4 x1**.
3. Giữ `QUICK = True` → **Run All**.
4. Kiểm tra: UT đạt `[val] seq-acc` gần 1.0; ô số 6 in ra bảng so sánh, ô số 7 in ra hình.

Kết quả QUICK (chuỗi ngắn, mô hình nhỏ) chỉ dùng để kiểm tra mã, **không** đưa vào báo cáo.

## Bước 3: Đo thời gian 1 lần chạy thật (04–05/12)

```python
TASK = "reverse"; MODELS = ["ut"]; SEEDS = [1]; QUICK = False
```

**Save Version → Save & Run All (Commit)** để chạy nền. Đọc dòng `(còn ~… phút)` trong log và thời gian `train … phút, test … phút` ở cuối. Ghi lại vào `docs/experiment_log.md`.

## Bước 4: Chạy đủ ma trận (06–08/12): 27 lần chạy

| Phiên Kaggle | TASK | MODELS | SEEDS |
|---|---|---|---|
| 1 | `"reverse"` | `["ut", "transformer", "lstm"]` | `[1, 2, 3]` |
| 2 | `"copy"` | `["ut", "transformer", "lstm"]` | `[1, 2, 3]` |
| 3 | `"addition"` | `["ut", "transformer", "lstm"]` | `[1, 2, 3]` |

Kaggle cho chạy **2 phiên song song**. Nếu 1 phiên vượt 12 giờ, tách theo mô hình (ví dụ `MODELS = ["ut"]` riêng một phiên).

Sau mỗi phiên: tab **Output** → tải các file trong `outputs/e2_algorithmic/` → chép vào `docs/results/e2_algorithmic/` trong repo.

## Bước 5: Tổng hợp & so sánh

Ô số 6 và 7 của notebook đọc **mọi** file JSON trong thư mục kết quả. Để tổng hợp tất cả các phiên, chép hết JSON vào `outputs/e2_algorithmic/` (Kaggle: *Add Input* → upload thư mục), rồi chạy lại riêng ô 6–7 với từng `TASK`. Kết quả:

- `<task>_comparison.csv`: bảng nhóm (mean ± std) so với gốc, kèm Δ. Dùng cho Results.
- `<task>_char_acc_by_length.png`: hình char-acc theo độ dài. Dùng cho Results.

Cách đánh giá:
- **Tái lập định tính:** thứ hạng UT > LSTM, Transformer có giữ không?
- **Tái lập định lượng:** con số gốc có nằm trong khoảng mean ± 2·std của nhóm không? So riêng nhóm độ dài **301–400**.

## Bước 6: Commit (mỗi ngày làm việc)

```bash
git checkout that
git add docs/results/e2_algorithmic docs/experiment_log.md notebooks/that_algorithmic.ipynb
git commit -m "e2: reverse, ut/transformer/lstm, seeds 1-3"
git push
```

## Bước 7: Mở rộng (nếu còn GPU, 09/12)

| Câu hỏi | Sửa trong notebook |
|---|---|
| UT + ACT có giúp không? (bài gốc không báo cáo) | thêm `"ut_act"` vào `MODELS` |
| UT hơn chỉ vì sâu hơn? | `CFG["transformer_layers"] = 8` rồi chạy `transformer` (đổi tên file kết quả để không ghi đè) |
| Random position offset quan trọng thế nào? | `CFG["random_pos_offset"] = False` với `ut` |

## Bước 8: Viết báo cáo và thuyết trình

- **Methods:** mô hình UT/ACT (công thức chung của nhóm) và cài đặt E2 (dữ liệu, offset, các chỗ khác gốc: 50K bước, batch 128 mẫu).
- **Results:** bảng so sánh, hình theo độ dài, 1–2 ví dụ dự đoán sai (trường `examples` trong JSON).
- **Discussion:** tổng quát hoá độ dài; nguyên nhân khác biệt.
- **Thuyết trình (khoảng 3 phút):** bài toán → bảng gốc vs nhóm → hình theo độ dài → kết luận.

## Nếu thiếu thời gian (cắt theo thứ tự)

1. Bỏ phần mở rộng.
2. `CFG["n_test"] = 2000` (giải mã nhanh hơn 5 lần; ghi rõ trong báo cáo).
3. LSTM chỉ chạy 1 seed.
4. `CFG["max_steps"] = 30_000`.
