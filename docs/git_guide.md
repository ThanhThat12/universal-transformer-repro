# Hướng dẫn Git ngắn

```bash
# lần đầu
git clone https://github.com/ThanhThat12/universal-transformer-repro.git
cd universal-transformer-repro
git config user.name  "Tên GitHub của bạn"
git config user.email "email-github@example.com"
git checkout <nhánh-của-bạn>      # that | quang | toan

# mỗi lần làm việc
git pull
# ... sửa notebook, thêm docs ...
git add .
git commit -m "babi: add data loading"
git push
```

Quy tắc:
- Mỗi người **chỉ commit vào nhánh của mình**, bằng tài khoản GitHub của mình (GV xem lịch sử commit).
- Commit nhỏ, thường xuyên (ít nhất mỗi ngày làm việc 1 lần).
- Không commit dữ liệu thô, checkpoint (`.gitignore` đã chặn).
- Khi xong: mở Pull Request từ nhánh của bạn vào `main`.
- Trên Colab/Kaggle: tải notebook về (File → Download .ipynb), chép vào `notebooks/` rồi commit từ máy bạn.
