# Nhật ký thực nghiệm

Mỗi lần chạy thêm 1 dòng (kể cả lần lỗi).

| Ngày | Người | Thực nghiệm | Mô hình | Seed | Thay đổi so với gốc | GPU / thời gian | Kết quả | Ghi chú |
|---|---|---|---|---|---|---|---|---|
| 2026-12-04 | Quang | E1 bAbI 1K joint | `transformer-L8` | 1 | bs=32, 9K/30K bước, fact-enc, L=8 (ablation) | Tesla T4 / 5.6m | err=26.18%, fail=18/20 | best@4500 (val=76.0%) |
| 2026-12-04 | Quang | E1 bAbI 1K joint | `transformer` | 1 | bs=32, 30K/30K bước, fact-enc | Tesla T4 / 8.1m | err=17.50%, fail=12/20 | best@29000 (val=85.2%) |
| 2026-12-04 | Quang | E1 bAbI 1K joint | `transformer` | 2 | bs=32, 30K/30K bước, fact-enc | Tesla T4 / 8.0m | err=17.26%, fail=11/20 | best@29500 (val=84.8%) |
| 2026-12-04 | Quang | E1 bAbI 1K joint | `transformer` | 3 | bs=32, 25K/30K bước, fact-enc | Tesla T4 / 6.8m | err=18.05%, fail=13/20 | best@20500 (val=84.6%) |
| 2026-12-04 | Quang | E1 bAbI 1K joint | `ut_act-bias_neg1` | 1 | bs=32, 30K/30K bước, fact-enc, bias=-1.0, tau=0.001 | Tesla T4 / 19.8m | err=16.14%, fail=11/20 | best@28500 (val=85.9%); ponder T1/T2/T3=8.07/8.01/8.05 |
| 2026-12-04 | Quang | E1 bAbI 1K joint | `ut_act` | 1 | bs=32, 25K/30K bước, fact-enc | Tesla T4 / 14.6m | err=17.95%, fail=12/20 | best@20500 (val=84.5%); ponder T1/T2/T3=5.17/5.44/5.29 |
| 2026-12-04 | Quang | E1 bAbI 1K joint | `ut_act` | 2 | bs=32, 30K/30K bước, fact-enc | Tesla T4 / 18.1m | err=16.05%, fail=11/20 | best@29500 (val=85.8%); ponder T1/T2/T3=6.73/7.74/6.96 |
| 2026-12-04 | Quang | E1 bAbI 1K joint | `ut_act` | 3 | bs=32, 30K/30K bước, fact-enc | Tesla T4 / 17.5m | err=17.51%, fail=11/20 | best@30000 (val=86.1%); ponder T1/T2/T3=6.02/6.11/6.13 |
| 2026-12-04 | Quang | E1 bAbI 1K joint | `ut` | 1 | bs=32, 30K/30K bước, fact-enc | Tesla T4 / 16.2m | err=13.98%, fail=8/20 | best@28500 (val=88.0%) |
| 2026-12-04 | Quang | E1 bAbI 1K joint | `ut` | 2 | bs=32, 30K/30K bước, fact-enc | Tesla T4 / 16.0m | err=14.55%, fail=8/20 | best@28000 (val=87.4%) |
| 2026-12-04 | Quang | E1 bAbI 1K joint | `ut` | 3 | bs=32, 30K/30K bước, fact-enc | Tesla T4 / 16.1m | err=14.12%, fail=8/20 | best@28500 (val=87.7%) |
| 2026-12-04 | Quang | E1 bAbI 10K joint | `transformer-L8` | 1 | bs=32, 10K/50K bước, fact-enc, L=8 (ablation) | Tesla T4 / 7.8m | err=24.84%, fail=18/20 | best@5500 (val=75.5%) |
| 2026-12-04 | Quang | E1 bAbI 10K joint | `transformer` | 1 | bs=32, 50K/50K bước, fact-enc | Tesla T4 / 19.0m | err=11.49%, fail=7/20 | best@50000 (val=88.8%) |
| 2026-12-04 | Quang | E1 bAbI 10K joint | `transformer` | 2 | bs=32, 50K/50K bước, fact-enc | Tesla T4 / 19.2m | err=11.84%, fail=7/20 | best@50000 (val=88.6%) |
| 2026-12-04 | Quang | E1 bAbI 10K joint | `transformer` | 3 | bs=32, 50K/50K bước, fact-enc | Tesla T4 / 19.2m | err=11.28%, fail=7/20 | best@49000 (val=88.9%) |
| 2026-12-04 | Quang | E1 bAbI 10K joint | `ut_act-bias_neg1` | 1 | bs=32, 46K/50K bước, fact-enc, bias=-1.0, tau=0.001 | Tesla T4 / 39.4m | err=11.20%, fail=5/20 | best@41500 (val=89.2%); ponder T1/T2/T3=8.36/8.97/8.96 |
| 2026-12-04 | Quang | E1 bAbI 10K joint | `ut_act` | 1 | bs=32, 46K/50K bước, fact-enc | Tesla T4 / 36.5m | err=11.20%, fail=5/20 | best@41000 (val=89.2%); ponder T1/T2/T3=6.82/8.64/8.54 |
| 2026-12-04 | Quang | E1 bAbI 10K joint | `ut_act` | 2 | bs=32, 50K/50K bước, fact-enc | Tesla T4 / 41.1m | err=10.70%, fail=5/20 | best@50000 (val=89.6%); ponder T1/T2/T3=7.01/8.84/8.88 |
| 2026-12-04 | Quang | E1 bAbI 10K joint | `ut_act` | 3 | bs=32, 44K/50K bước, fact-enc | Tesla T4 / 35.0m | err=10.38%, fail=4/20 | best@39000 (val=90.0%); ponder T1/T2/T3=7.26/8.80/8.89 |
| 2026-12-04 | Quang | E1 bAbI 10K joint | `ut` | 1 | bs=32, 50K/50K bước, fact-enc | Tesla T4 / 34.8m | err=9.97%, fail=4/20 | best@47500 (val=90.2%) |
| 2026-12-04 | Quang | E1 bAbI 10K joint | `ut` | 2 | bs=32, 50K/50K bước, fact-enc | Tesla T4 / 34.6m | err=10.31%, fail=4/20 | best@46500 (val=90.1%) |
| 2026-12-04 | Quang | E1 bAbI 10K joint | `ut` | 3 | bs=32, 48K/50K bước, fact-enc | Tesla T4 / 33.6m | err=10.29%, fail=4/20 | best@43500 (val=90.1%) |
