# Demo bAbI 10K của nhóm 15

Mở `checkpoints/Demo_bAbI.html` bằng Chrome hoặc Edge. Nhấn F11 để trình chiếu. Trang đã chứa trọng số của ba mô hình, có thể chép riêng tệp HTML sang máy khác. Tệp này nằm trong thư mục checkpoints mà Git bỏ qua.

## Kịch bản 90 giây

- **0–20 giây**. Đọc tình huống cho cả lớp. “Sandra cầm hộp sữa, ra vườn, đặt sữa xuống rồi đi vào phòng tắm. Theo mọi người, hộp sữa ở đâu?” Chờ lớp trả lời.
- **20–40 giây**. Nhấn **Chạy mô hình**. “Đây là mẫu số 182 trong tập kiểm thử tác vụ 2. Transformer hai lớp đoán phòng tắm. UT và UT có ACT trả lời đúng là vườn. Muốn trả lời đúng câu này phải liên kết nơi Sandra đến với lúc cô ấy đặt sữa xuống.”
- **40–60 giây**. Nhấn **Bỏ câu 3** rồi **Chạy mô hình**. “Em bỏ đúng một câu. Bây giờ Sandra vẫn cầm sữa nên đáp án đổi thành phòng tắm. Cả ba mô hình đều trả lời đúng.” Đây là biến thể do nhóm tạo.
- **60–90 giây**. Nhấn **02 · Kết quả 10K**. “Ví dụ vừa rồi chỉ minh họa một tình huống. Trên 20.000 câu hỏi và trung bình ba lần chạy, UT giảm tỷ lệ lỗi từ 11,54% xuống 10,19%. ACT cho phép điều chỉnh số lượt xử lý theo từng vị trí. Trong thực nghiệm của nhóm, UT có ACT đạt 10,76% lỗi, vẫn cao hơn UT cố định.”

## Khi thầy hỏi

- **Có chạy thật không?** Bấm chạy sẽ mã hóa các câu tiếng Anh và tính đầu ra từ trọng số đã huấn luyện. Bản dịch tiếng Việt và nhãn đúng chỉ dùng để hiển thị. Các biểu đồ tổng hợp lấy từ log.
- **Vì sao có 8,99 khi giới hạn là 8?** Mô hình cập nhật 8 lượt. Chi phí N + R cộng thêm phần dư gần 0,99 tại câu hỏi. Đây là chi phí tính toán theo định nghĩa ACT.
- **Vì sao chưa kết luận ACT luôn tốt hơn?** Trên 10K, chi phí trung bình tăng khi số câu hỗ trợ tăng từ 1 đến 4, rồi giảm nhẹ ở 5. ACT chưa cải thiện tỷ lệ lỗi so với UT cố định. Không suy ra độ khó của một mẫu chỉ từ chỉ số này.
- **Vì sao khác bài báo?** Nhóm dùng mặt nạ vị trí cố định khi mã hóa câu và báo cáo trung bình 3 seed. Bài báo học mặt nạ và chọn mô hình theo tập xác thực trong 10 lượt. Các khác biệt này giới hạn so sánh trực tiếp.

## Tạo lại tệp

Tại thư mục gốc, chạy `.venv\Scripts\python.exe demo_babi\build.py` với PyTorch CPU và NumPy. Cần ba checkpoint seed 1 của Transformer 2L, UT và UT+ACT trong `checkpoints/e1_babi/10k` và các log JSON seed 1–3 tại `docs/results/e1_babi/10k`. Mã suy luận trong `model.js` triển khai lại phép tính của `notebooks/quang_demo.ipynb` cho ba cấu hình này. Bản trình chiếu chỉ có hai đầu vào định sẵn.

Nếu không mở được HTML, dùng `docs/Demo_bAbI_du_phong.pdf` và nói rõ đây là ảnh chụp lần chạy trước.
