# Hướng dẫn cho Thật: Reverse, dùng trọn 30 giờ GPU

**Nhánh:** `that` · **Notebook:** `notebooks/that_algorithmic.ipynb` (huấn luyện), `notebooks/that_demo.ipynb` (demo) · **Bảng gốc:** Bảng 4, cột Reverse

| Mô hình | char-acc (gốc) | seq-acc (gốc) |
|---|---|---|
| LSTM | 0.66 | 0.11 |
| Transformer | 0.13 | 0.06 |
| UT | **0.96** | **0.46** |

## Mục tiêu khi dùng 30 giờ

"Kết quả tốt nhất" ở đây là **tái lập sát bài gốc nhất và kết luận đáng tin nhất**, không phải chọn số đẹp. 30 giờ được dùng cho 3 việc:

1. **Huấn luyện lâu hơn:** 100K bước thay vì 50K (gốc 250K). Đây là điểm lệch lớn nhất so với bài gốc.
2. **Nhiều seed:** 5 seed để có mean ± std đáng tin.
3. **Ablation** trả lời câu hỏi "vì sao", cùng 1 lần chạy 250K bước đúng như gốc để đo ảnh hưởng của số bước huấn luyện.

Tốc độ đo được: UT khoảng **1.2 phút / 1000 bước** trên T4, tức khoảng 2 giờ train cho 100K bước, chưa tính test.

---

## Kế hoạch theo mức ưu tiên

Chạy hết mức 1 rồi mới sang mức 2, 3, 4. Theo dõi quota GPU ở góc phải trang Kaggle; hết quota thì dừng ở mức đang làm.

| Mức | Lần chạy | Câu hỏi trả lời | GPU ước tính |
|---|---|---|---|
| **1. Chính** | UT, Transformer, LSTM × seed 1–5, 100K bước | Tái lập Bảng 4 (Reverse) với mean ± std | ~18–20 giờ |
| **2. Độ sâu** | Transformer **8 lớp** × seed 1–2 | UT hơn nhờ chia sẻ trọng số hay chỉ vì sâu hơn? (8 lớp riêng so với 1 khối lặp 8 lần) | ~4–5 giờ |
| **3. Số bước** | UT × seed 1, **250K bước, không dừng sớm** | Huấn luyện đúng như gốc thì có tiến gần 0.96 không? | ~5–6 giờ |
| 4. Thêm (nếu còn) | UT không có random offset × 1; UT+ACT × 1 | Vai trò của offset; dynamic halting có giúp không? | ~2.5 giờ mỗi lần |

Lần chạy đo thời gian đang chạy (UT seed 1, 50K bước) **cứ để chạy hết**. Nó cho biết thời gian test thật, và là một điểm dữ liệu cho phân tích số bước (50K / 100K / 250K).

## Các phiên Kaggle (tối đa 2 phiên song song, mỗi phiên ≤ 12 giờ)

Mỗi phiên: Import notebook → GPU T4 → sửa **ô Cấu hình** như bảng → `QUICK = False` → **Save Version → Save & Run All (Commit)**.

| Phiên | Chạy khi | Ô cấu hình | Ước tính |
|---|---|---|---|
| **P1** | ngay | `MODELS=["ut"]` · `SEEDS=[1,2,3]` · `TAG=""` · `OVERRIDES={}` | ~7 giờ |
| **P2** | ngay (song song P1) | `MODELS=["transformer","lstm"]` · `SEEDS=[1,2,3,4,5]` · `TAG=""` · `OVERRIDES={}` | ~6–9 giờ |
| **P3** | P1 xong | `MODELS=["ut"]` · `SEEDS=[4,5]` · `TAG=""` · `OVERRIDES={}` | ~5 giờ |
| **P4** | P2 xong | `MODELS=["transformer"]` · `SEEDS=[1,2]` · `TAG="L8"` · `OVERRIDES={"transformer_layers": 8}` | ~4–5 giờ |
| **P5** | còn quota | `MODELS=["ut"]` · `SEEDS=[1]` · `TAG="250k"` · `OVERRIDES={"max_steps": 250_000, "stop_at_perfect": False}` | ~5–6 giờ |
| P6 | còn quota | `MODELS=["ut"]` · `SEEDS=[1]` · `TAG="nooffset"` · `OVERRIDES={"random_pos_offset": False}` | ~2.5 giờ |
| P7 | còn quota | `MODELS=["ut_act"]` · `SEEDS=[1]` · `TAG=""` · `OVERRIDES={}` | ~2.5 giờ |

Lịch dự kiến: P1 và P2 chạy hôm nay (04/12) → P3 và P4 ngày 05/12 → P5 (P6, P7) ngày 05–06/12. Xong trước mốc 08/12.

> [!TIP]
> - Sau khoảng 5 phút mỗi phiên, mở log xem dòng `step 500 … (còn ~X phút)`. Nếu X lớn hơn mức dự kiến nhiều, giảm số seed của phiên đó.
> - Nếu phiên P2 vượt 12 giờ: tách thành `["transformer"]` và `["lstm"]`.
> - Nếu phần **test** quá chậm (dòng cuối `test … phút` > 30): thêm `"n_test": 5000` vào OVERRIDES cho mọi phiên, rồi ghi rõ trong báo cáo.

## Sau mỗi phiên

1. Tab **Output** → tải toàn bộ `outputs/e2_algorithmic/`.
2. `*.json`, `*.png`, `*.csv` → chép vào `docs/results/e2_algorithmic/` → commit:
   ```bash
   git checkout that
   git add docs/results/e2_algorithmic docs/experiment_log.md
   git commit -m "e2 reverse: ut seeds 1-3 (100k steps)"
   git push
   ```
3. `*.pt` → giữ trong một thư mục trên máy/Drive (dùng cho demo, không commit).
4. Ghi 1 dòng / lần chạy vào `docs/experiment_log.md` (mô hình, seed, tag, thời gian train và test, char-acc, seq-acc).

## Tổng hợp kết quả

1. Chép **tất cả** JSON vào `outputs/e2_algorithmic/` (cạnh notebook trên máy, hoặc *Add Input* trên Kaggle).
2. Chạy **ô 1** (siêu tham số) và **ô 6–7**. **Không** chạy ô 5 (huấn luyện).
3. Nhận được `reverse_comparison.csv` (mỗi dòng là một mô hình hoặc ablation, kèm cột gốc và Δ) và `reverse_char_acc_by_length.png`.

## Phân tích để viết báo cáo

| Câu hỏi | Dùng kết quả nào |
|---|---|
| Thứ hạng UT > LSTM > Transformer (như gốc) có giữ không? | Mức 1: mean ± std |
| Số gốc có nằm trong mean ± 2·std của nhóm? Nhóm độ dài **301–400** so với gốc? | Mức 1, bảng theo độ dài |
| Mô hình nào sụt ngay sau độ dài 40? | Hình char-acc theo độ dài |
| UT hơn nhờ chia sẻ trọng số hay nhờ độ sâu? | Mức 2: so `transformer-L8` với `ut` |
| Huấn luyện lâu hơn có giúp ngoại suy độ dài? | UT seed 1: 50K (lần đo) → 100K (mức 1) → 250K (mức 3) |
| Offset và ACT đóng góp gì? | Mức 4 |
| Mô hình sai kiểu gì? | Trường `examples` trong JSON; demo |

Các nguyên nhân khác biệt cần bàn: số bước huấn luyện, batch theo số mẫu (128) thay vì 4096 token, dừng sớm khi validation = 100%, độ dài test ngẫu nhiên 1–400, cấu hình LSTM và Transformer gốc không được công bố, khác framework (PyTorch / TensorFlow).

## Demo (`that_demo.ipynb`)

1. Chép `reverse_ut_s1.pt`, `reverse_transformer_s1.pt`, `reverse_lstm_s1.pt` vào `notebooks/checkpoints/`.
2. Run All (CPU, không cần mạng). Kéo **Độ dài** 10 → 80 → 200 → 400 → **Chuỗi ngẫu nhiên**.
3. Quay video dự phòng.
