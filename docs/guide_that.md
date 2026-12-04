# Hướng dẫn cho Thật: tái lập E2, Copy / Reverse / Addition (3 tài khoản Kaggle)

**Nhánh:** `that` · **Notebook huấn luyện:** `notebooks/that_algorithmic.ipynb` · **Demo:** `notebooks/that_demo.ipynb` · **Bảng gốc:** Bảng 4

Đo thực tế (T4, UT, reverse): **khoảng 1.2 phút / 1000 bước**, tức train khoảng 1 giờ cho 50K bước, chưa tính thời gian test.

---

## 1. Chia việc cho 3 tài khoản

Mỗi tài khoản phụ trách **một tác vụ**, chạy **2 phiên song song** (Kaggle cho 2 phiên GPU/tài khoản, mỗi phiên tối đa 12 giờ, khoảng 30 giờ GPU/tuần).

| Tài khoản | TASK | Phiên 1 | Phiên 2 | Tổng GPU (ước tính) |
|---|---|---|---|---|
| **#1** | `reverse` (trọng tâm) | `MODELS=["ut"]`, `SEEDS=[1,2,3,4,5]` | `MODELS=["transformer","lstm"]`, `SEEDS=[1,2,3,4,5]` → sau đó chạy ablation (mục 3) | ~15–20 giờ |
| **#2** | `copy` | `MODELS=["ut"]`, `SEEDS=[1,2,3,4,5]` | `MODELS=["transformer","lstm"]`, `SEEDS=[1,2,3,4,5]` | ~10–12 giờ |
| **#3** | `addition` | `MODELS=["ut"]`, `SEEDS=[1,2,3,4,5]` | `MODELS=["transformer","lstm"]`, `SEEDS=[1,2,3,4,5]` | ~10–12 giờ |

- Tổng 45 lần chạy chính (3 tác vụ × 3 mô hình × 5 seed) + 6 lần ablation.
- Thời gian thực tế: khoảng **1–1.5 ngày** vì 6 phiên chạy song song.
- Nếu phiên `ut` 5 seed có nguy cơ vượt 12 giờ (UT khoảng 1.3–1.5 giờ/seed kể cả test), tách thành `SEEDS=[1,2,3]` và `SEEDS=[4,5]`.

> [!NOTE]
> Copy thường hội tụ nhanh. Notebook tự dừng khi validation đạt 100%, nên tài khoản #2 có thể xong sớm. Khi đó dùng giờ GPU còn lại cho ablation của Reverse.

## 2. Các bước trên mỗi tài khoản

1. **New Notebook → File → Import Notebook** → `notebooks/that_algorithmic.ipynb`.
2. **Settings:** Accelerator = **GPU T4 x1**; Persistence = *Files only* (để giữ output).
3. Ô **Cấu hình:** đặt `TASK`, `MODELS`, `SEEDS` theo bảng trên; `QUICK = False`; `TAG = ""`; `OVERRIDES = {}`.
4. **Save Version → Save & Run All (Commit)**. Phiên chạy nền, có thể tắt máy.
5. Sau khoảng 5 phút, mở log kiểm tra dòng `step 500 … (còn ~X phút)`.
6. Chạy xong: tab **Output** → tải toàn bộ `outputs/e2_algorithmic/`:
   - `*.json`, `*.png`, `*.csv` → chép vào `docs/results/e2_algorithmic/` trong repo → commit.
   - `*.pt` (checkpoint) → giữ trên máy/Drive cho demo (không commit).

## 3. Ablation cho Reverse (tài khoản #1, phiên 2 sau khi xong lần chạy chính)

| Câu hỏi | Ô cấu hình |
|---|---|
| UT hơn chỉ vì sâu hơn? (Transformer 8 lớp = cùng độ sâu với T=8) | `MODELS=["transformer"]; SEEDS=[1,2]; TAG="L8"; OVERRIDES={"transformer_layers": 8}` |
| Random position offset đóng góp bao nhiêu? | `MODELS=["ut"]; SEEDS=[1,2]; TAG="nooffset"; OVERRIDES={"random_pos_offset": False}` |
| Dynamic halting (ACT) có giúp không? | `MODELS=["ut_act"]; SEEDS=[1,2]; TAG=""` |

File kết quả có hậu tố tag (ví dụ `reverse_transformer-L8_s1.json`) nên không ghi đè lần chạy chính. Bảng so sánh hiện chúng thành dòng riêng.

## 4. Tổng hợp & so sánh

1. Chép tất cả JSON của một tác vụ vào cùng một thư mục `outputs/e2_algorithmic/` (trên máy: chạy Jupyter từ thư mục chứa `outputs/`; trên Kaggle: *Add Input → Upload*).
2. Đặt `TASK` tương ứng, chạy **riêng ô 1** (siêu tham số) và **ô 6–7**. Không chạy ô 5 (huấn luyện).
3. Kết quả: `<task>_comparison.csv` (mean ± std, gốc, Δ) và `<task>_char_acc_by_length.png`.

Cách đánh giá (`docs/paper_results.md`, Bảng 4):
- **Định tính:** thứ hạng UT > LSTM, Transformer có giữ ở cả 3 tác vụ không?
- **Định lượng:** con số gốc có nằm trong khoảng mean ± 2·std của nhóm không? Xem thêm nhóm độ dài **301–400**.

## 5. Demo cho buổi thi (`that_demo.ipynb`)

1. Chép `reverse_ut_s1.pt`, `reverse_transformer_s1.pt`, `reverse_lstm_s1.pt` (và các tác vụ khác nếu muốn) vào `notebooks/checkpoints/`.
2. Mở `that_demo.ipynb` (chạy trên CPU, không cần mạng) → Run All.
3. Kéo thanh **Độ dài** (10 → 400) → **Chuỗi ngẫu nhiên**: xem 3 mô hình đảo chuỗi, ký tự đúng xanh / sai đỏ.
4. Kịch bản khoảng 1 phút: độ dài 10 (tất cả đúng) → 80 → 200 (Transformer, LSTM sụt) → mở hình char-acc theo độ dài.
5. Đặt `TASK = "addition"` để demo phép cộng (gõ `98765+4321`).

Quay sẵn **video dự phòng** màn hình demo.

## 6. Commit (mỗi ngày làm việc)

```bash
git checkout that
git add docs/results/e2_algorithmic docs/experiment_log.md
git commit -m "e2: reverse ut seeds 1-5"
git push
```

## 7. Báo cáo

- **Methods:** mô hình UT/ACT (công thức chung), cài đặt E2: dữ liệu như t2t, random offset, các chỗ khác gốc (50K bước, batch 128 mẫu, 5 seed, LSTM tự cấu hình).
- **Results:** bảng 3 tác vụ (gốc vs nhóm), hình theo độ dài, bảng ablation (Reverse), 1–2 ví dụ lỗi.
- **Discussion:** tổng quát hoá độ dài; vì sao Addition khó; UT hơn nhờ chia sẻ trọng số hay nhờ độ sâu (ablation L8); vai trò của offset.

## Nếu thiếu thời gian (cắt theo thứ tự)

1. Bỏ ablation ACT → 2. Copy và Addition chỉ 3 seed → 3. `OVERRIDES={"n_test": 2000}` → 4. LSTM chỉ 2 seed.
