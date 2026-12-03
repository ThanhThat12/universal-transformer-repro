# Reproducing Universal Transformers

Tái lập thực nghiệm bài báo **Universal Transformers** (Dehghani et al., ICLR 2019, [arXiv:1807.03819](https://arxiv.org/abs/1807.03819)).

## Thành viên & nhánh

| Thành viên | Thực nghiệm | Nhánh | Notebook |
|---|---|---|---|
| Thật | Copy / Reverse / Addition (Bảng 4) | `that` | `notebooks/that_algorithmic.ipynb` |
| Quang | bAbI QA + ponder time (Bảng 1) | `quang` | `notebooks/quang_babi.ipynb` |
| Toàn | Learning to Execute (Bảng 5, 6) | `toan` | `notebooks/toan_lte.ipynb` |

## Cấu trúc

```
data/         dữ liệu (hướng dẫn tải trong data/README.md; file lớn không commit)
docs/         kế hoạch, cấu hình gốc, kết quả bài gốc, hướng dẫn Git, nhật ký thực nghiệm
notebooks/    mỗi thành viên 1 notebook (chạy trên Colab / Kaggle)
```

## Cách làm việc

```bash
git clone https://github.com/ThanhThat12/universal-transformer-repro.git
cd universal-transformer-repro
git checkout that        # hoặc quang / toan
# ... làm việc trong notebook của bạn ...
git add . && git commit -m "mô tả ngắn" && git push
```

Chi tiết: [docs/git_guide.md](docs/git_guide.md).
