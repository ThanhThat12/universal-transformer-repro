# Dữ liệu

| Thực nghiệm | Nguồn | Cách lấy |
|---|---|---|
| bAbI (Quang) | bAbI v1.2, Facebook Research | Tải `tasks_1-20_v1-2.tar.gz` từ http://www.thespermwhale.com/jaseweston/babi/tasks_1-20_v1-2.tar.gz (dự phòng: https://s3.amazonaws.com/text-datasets/babi_tasks_1-20_v1-2.tar.gz), giải nén vào `data/raw/babi/` |
| Copy / Reverse / Addition (Thật) | Sinh tự động | Train 100K mẫu, độ dài ~U[1, 40]; test 10K mẫu, độ dài ~U[1, 400] (theo tensor2tensor) |
| Learning to Execute (Toàn) | Sinh tự động | Theo Zaremba & Sutskever (2015): memorization dài ≤ 55; program length 5, nesting 2 |

Quy ước:
- `data/raw/`: dữ liệu thô tải về (**không commit**, đã có trong `.gitignore`).
- `data/<tên>/`: file nhỏ dùng chung có thể commit (ví dụ mẫu dữ liệu, thống kê).
