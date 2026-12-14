# Reproducing Universal Transformers

| | |
|---|---|
| **Tên học phần** | Các hệ thống thông minh |
| **Lớp học phần** | 1024100.2610.22.10 |
| **Giảng viên** | TS. Ninh Khánh Duy |
| **Nhóm** | 15 |
| **Tên đề tài (bài báo)** | *Universal Transformers*: M. Dehghani, S. Gouws, O. Vinyals, J. Uszkoreit, Ł. Kaiser. ICLR 2019. [arXiv:1807.03819](https://arxiv.org/abs/1807.03819) |

## Thành viên nhóm

| STT | Họ và tên | MSSV | GitHub ID | Thực nghiệm | Nhánh |
|---|---|---|---|---|---|
| 1 | Lê Nguyễn Thành Thật | 102220253 | [@ThanhThat12](https://github.com/ThanhThat12) | Reverse (Bảng 4) | `that` |
| 2 | Trần Xuân Quang | 102220247 | [@WuangTX](https://github.com/WuangTX) | bAbI QA + ponder time (Bảng 1) | `quang` |
| 3 | Trần Minh Toàn | 102220171 | [@minhtoan0101](https://github.com/minhtoan0101) | Learning to Execute (Bảng 5, 6) | `toan` |

Đóng góp mã nguồn của từng thành viên: xem tab **Insights → Contributors** và lịch sử commit trên từng nhánh.

---

Tái lập thực nghiệm bài báo **Universal Transformers** bằng PyTorch trên GPU Kaggle/Colab.

## Cấu trúc

```
data/         dữ liệu (hướng dẫn tải trong data/README.md; file lớn không commit)
docs/         kế hoạch, cấu hình gốc, kết quả bài gốc, hướng dẫn Git, nhật ký thực nghiệm
notebooks/    notebook của từng thành viên (chạy trên Kaggle / Colab)
```

| Thành viên | Notebook | Hướng dẫn |
|---|---|---|
| Thật | `notebooks/that_reverse.ipynb`, `notebooks/that_demo.ipynb` | `docs/guide_that.md` |
| Quang | `notebooks/quang_babi.ipynb`, `notebooks/quang_demo.ipynb` | |
| Toàn | `notebooks/toan_lte.ipynb` | |

## Cách làm việc

```bash
git clone https://github.com/ThanhThat12/universal-transformer-repro.git
cd universal-transformer-repro
git checkout that        # hoặc quang / toan
git add . && git commit -m "mô tả ngắn" && git push
```

Chi tiết: [docs/git_guide.md](docs/git_guide.md).
