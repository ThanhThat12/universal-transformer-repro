# Hướng dẫn cho Thật: Reverse trong 2 phiên Kaggle

**Nhánh:** `that` · **Notebook:** `notebooks/that_algorithmic.ipynb` (huấn luyện), `notebooks/that_demo.ipynb` (demo) · **Bảng gốc:** Bảng 4, cột Reverse

| Mô hình | char-acc (gốc) | seq-acc (gốc) |
|---|---|---|
| LSTM | 0.66 | 0.11 |
| Transformer | 0.13 | 0.06 |
| UT | **0.96** | **0.46** |

## Ý tưởng

- **2 phiên chạy song song**, mỗi phiên tối đa 11.5 giờ, tổng khoảng 23 giờ GPU. Kaggle cho chạy tối đa 2 phiên GPU cùng lúc, mỗi phiên tối đa 12 giờ.
- Mỗi phiên có một **danh sách công việc (`JOBS`) theo thứ tự ưu tiên**. Trước mỗi job, notebook ước tính thời gian và **bỏ qua job không kịp**, nên phiên không bị Kaggle cắt giữa chừng. Job quan trọng xếp trước, job "nếu còn giờ" xếp sau.
- Mỗi job xong lưu ngay JSON + `.pt`.
- Huấn luyện 100K bước (gốc 250K), 5 seed cho lần chạy chính.

## Bước 0: Chuẩn bị

1. Đẩy repo lên GitHub (`git push -u origin --all`) để lấy notebook bản mới nhất trên nhánh `that`.
2. Trên Kaggle: **dừng mọi phiên đang chạy** (kể cả lần đo thời gian) để có đủ 2 chỗ GPU.

## Bước 1: Tạo 2 notebook trên Kaggle

Làm 2 lần (phiên A và phiên B): **New Notebook → File → Import Notebook** → `that_algorithmic.ipynb` → **Settings: GPU T4 x1**.

Trong **ô Cấu hình** của mỗi notebook, đặt `QUICK = False`, `TASK = "reverse"`, rồi dán danh sách `JOBS` tương ứng:

### Phiên A: UT

```python
JOBS = [
    # Ưu tiên 1: tái lập chính
    dict(model="ut", seed=1), dict(model="ut", seed=2), dict(model="ut", seed=3),
    dict(model="ut", seed=4), dict(model="ut", seed=5),
    # Nếu còn giờ: vai trò của random position offset
    dict(model="ut", seed=1, tag="nooffset", overrides={"random_pos_offset": False}),
]
```

### Phiên B: baseline + ablation

```python
JOBS = [
    # Ưu tiên 1: tái lập chính
    *[dict(model="transformer", seed=s) for s in [1, 2, 3, 4, 5]],
    *[dict(model="lstm", seed=s) for s in [1, 2, 3, 4, 5]],
    # Ưu tiên 2: UT hơn nhờ chia sẻ trọng số hay chỉ vì sâu hơn? (Transformer 8 lớp = độ sâu của UT)
    dict(model="transformer", seed=1, tag="L8", overrides={"transformer_layers": 8}),
    dict(model="transformer", seed=2, tag="L8", overrides={"transformer_layers": 8}),
    # Nếu còn giờ
    dict(model="ut_act", seed=1),
]
```

Sau đó: **Save Version → Save & Run All (Commit)** cho cả 2 notebook. Phiên chạy nền, có thể tắt máy.

> [!TIP]
> - Khoảng 5 phút sau, mở log mỗi phiên, xem dòng `step 500 … (còn ~X phút)` để chắc là đang chạy trên GPU.
> - Cuối log có dòng `Xong … job` và `Bỏ qua: …` cho biết job nào đã chạy, job nào bị bỏ vì không kịp giờ.
> - Lần chạy 250K bước (đúng như bài gốc) không vừa 2 phiên. Nếu sau này còn quota (khoảng 7 giờ), mở thêm 1 phiên: `JOBS = [dict(model="ut", seed=1, tag="250k", overrides={"max_steps": 250_000, "stop_at_perfect": False})]`.

## Bước 2: Khi 2 phiên chạy xong

1. Tab **Output** → tải toàn bộ `outputs/e2_algorithmic/` của cả 2 phiên.
2. `*.json`, `*.png`, `*.csv` → chép vào `docs/results/e2_algorithmic/` → commit:
   ```bash
   git checkout that
   git add docs/results/e2_algorithmic docs/experiment_log.md
   git commit -m "e2 reverse: ut/transformer/lstm 5 seeds + ablations"
   git push
   ```
3. `*.pt` → giữ trên máy/Drive cho demo (không commit).
4. Ghi vào `docs/experiment_log.md`: mỗi job một dòng (mô hình, seed, tag, thời gian train và test, char-acc, seq-acc).

## Bước 3: Tổng hợp

1. Chép JSON của **cả 2 phiên** vào cùng thư mục `outputs/e2_algorithmic/` (cạnh notebook trên máy).
2. Chạy **ô 1** (siêu tham số) và **ô 6–7**. **Không** chạy ô 5.
3. Nhận được `reverse_comparison.csv` (mỗi dòng là một mô hình hoặc ablation, kèm cột gốc và Δ) và `reverse_char_acc_by_length.png`.

## Phân tích để viết báo cáo

| Câu hỏi | Dùng kết quả nào |
|---|---|
| Thứ hạng UT > LSTM > Transformer (như gốc) có giữ không? | 5 seed: mean ± std |
| Số gốc có nằm trong mean ± 2·std của nhóm? Nhóm độ dài 301–400? | Bảng so sánh + bảng theo độ dài |
| Mô hình nào sụt ngay sau độ dài 40? | Hình char-acc theo độ dài |
| UT hơn nhờ chia sẻ trọng số hay nhờ độ sâu? | `transformer-L8` so với `ut` |
| Random offset, ACT đóng góp gì? | `ut-nooffset`, `ut_act` (nếu đã chạy) |
| Mô hình sai kiểu gì? | Trường `examples` trong JSON; demo |

Nguyên nhân khác biệt cần bàn: số bước (100K so với 250K), batch 128 mẫu thay vì 4096 token, dừng sớm khi validation = 100%, độ dài test ngẫu nhiên 1–400, cấu hình LSTM và Transformer gốc không được công bố, khác framework.

## Demo (`that_demo.ipynb`)

1. Chép `reverse_ut_s1.pt`, `reverse_transformer_s1.pt`, `reverse_lstm_s1.pt` vào `notebooks/checkpoints/`.
2. Run All (CPU, không cần mạng). Kéo **Độ dài** 10 → 80 → 200 → 400 → **Chuỗi ngẫu nhiên**.
3. Quay video dự phòng.
