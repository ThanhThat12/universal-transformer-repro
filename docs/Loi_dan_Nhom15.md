# Nhóm 15 · Tái lập Universal Transformers

Mục tiêu nói trong khoảng 8 phút 20 giây, dành thời gian còn lại cho chuyển người và thao tác trình chiếu. Phần demo và hỏi đáp có 5 phút riêng. Các câu in nghiêng là chỉ dẫn cho người trình bày.

## 1 · Giới thiệu — Thật, 25 giây

Kính chào thầy và các bạn. Nhóm 15 tìm hiểu Universal Transformers của Dehghani và cộng sự. Nếu một mô hình được dùng lại cùng một phép xử lý nhiều lần, liệu nó có suy luận tốt hơn? Nhóm xem xét câu hỏi này qua đảo chuỗi, hỏi đáp và dự đoán đầu ra chương trình.

## 2 · Kiến trúc — Thật, 55 giây

*Chỉ lần lượt vào các khối khác nhau, rồi lần theo mũi tên quay lại.*

Ở Transformer thông thường, mỗi lớp học bộ trọng số riêng. Với UT, kết quả của một bước được đưa trở lại cùng khối xử lý. Trọng số giữ nguyên, còn trạng thái đã thay đổi. Mô hình cũng nhận tín hiệu cho biết đang ở bước nào. Nếu dùng ACT, từng vị trí có thể tích lũy đủ xác suất dừng ở những thời điểm khác nhau. Vậy việc lặp lại có giúp mô hình áp dụng được một quy luật đã học vào chuỗi dài hơn không?

## 3 · Reverse — Thật, 50 giây

*Đọc ABCD từ phải sang trái rồi chỉ ranh giới 40.*

Quy tắc ở đây rất đơn giản. Ký tự cuối trở thành ký tự đầu, và cứ thế cho tới hết chuỗi. Nhóm chỉ cho mô hình học trên chuỗi dài tối đa 40 ký tự. Trên tập xác thực cùng khoảng độ dài, UT đạt mức đúng tuyệt đối sau 10 đến 24 nghìn bước, sớm hơn Transformer. Nhưng từ ký tự thứ 41 trở đi, nhóm đang kiểm tra một khả năng khác, đó là áp dụng quy luật ngoài khoảng đã học.

## 4 · Kết quả Reverse — Thật, 55 giây

*So hai giá trị của nhóm trước, sau đó mới nhắc mốc bài báo.*

Chỉ cần sai một ký tự thì cả chuỗi bị tính sai. Trung bình qua 5 seed, Transformer đúng 23,9% số chuỗi dài, còn UT dừng sớm đúng 15,5%. UT trong Bảng 4 của bài báo đạt 46%. Một giả thuyết là nhóm đã dừng khi tập xác thực ngắn đạt 100%, trước khi mô hình học được cách xử lý chuỗi dài. Muốn kiểm chứng, cần chạy UT lâu hơn trong cùng điều kiện. Sau đây Quang sẽ trình bày một dạng suy luận khác, khi mô hình phải nối các dữ kiện trong một câu chuyện.

## 5 · bAbI — Quang, 50 giây

*Đọc câu chuyện rồi dừng hai giây trước khi chỉ đáp án.*

Mary nhặt bóng. Mary đi ra vườn. John vào bếp. Theo thầy và các bạn, quả bóng ở đâu? Ta cần nối hai thông tin về Mary, còn câu về John không giúp trả lời. Đáp án là trong vườn. Đây là ví dụ minh họa bằng tiếng Việt. Khi demo, em dùng tiếng Anh theo từ vựng bAbI. Nhóm huấn luyện chung 20 tác vụ và thực hiện 22 lượt chạy, gồm cả các cấu hình đối chứng.

## 6 · Kết quả bAbI — Quang, 60 giây

*Chỉ cột 10K, nhấn mạnh lỗi càng thấp càng tốt.*

Với 10K, lỗi trung bình của Transformer là 11,54%, còn UT là 10,19%, giảm 1,35 điểm phần trăm. UT có lỗi thấp nhất ở cả hai quy mô. Thêm ACT thì lỗi 10K là 10,76%, nên trong cấu hình này UT cố định vẫn tốt hơn. Khi đối chiếu bài báo, em dùng lần chạy UT tốt nhất là 9,97%, cách khá xa 0,47% của tác giả. Nhóm có ba lần chạy chính cho mỗi cấu hình, bài báo chọn kết quả tốt nhất trong mười lần. Ngân sách huấn luyện cũng khác, nên chưa thể quy chênh lệch cho một nguyên nhân.

## 7 · ACT — Quang, 65 giây

*Đi từ cột đầu đến cột cuối. Tách rõ biểu đồ ba seed và thử nghiệm một seed.*

Khi câu hỏi cần một câu hỗ trợ, chi phí ACT trung bình tại câu hỏi là 6,02. Với bốn câu hỗ trợ, con số này lên 8,88, gần trần 9. Chi phí bằng số lần cập nhật cộng phần dư, nên có phần thập phân và không đo thời gian GPU. Bài báo lấy trung bình trên mọi vị trí, còn em đang đo tại câu hỏi. Em cũng thử giảm bias khởi tạo và giảm mức phạt để mô hình bớt dừng sớm. Ở seed 1, lỗi 1K giảm khoảng 1,81 điểm phần trăm nhưng lỗi 10K giữ nguyên. Vì thay cả hai tham số cùng lúc nên chưa tách được tác dụng riêng. Tiếp theo, Toàn sẽ minh họa cách đánh giá khi đầu ra là cả một chuỗi ký tự.

## 8 · Learning to Execute — Toàn, 50 giây

*Chỉ vào phép cộng rồi so từng chữ số.*

Nếu chạy lệnh in tổng của 128 và 47, ta nhận được 175. Nhiệm vụ của mô hình là đọc mã và dự đoán đầu ra. Giả sử mô hình trả lời 174. Hai chữ số đầu đúng nên điểm theo ký tự là hai phần ba. Nhưng người dùng cần kết quả chính xác, nên nếu xét cả chuỗi thì câu này được tính là sai. Đây chỉ là ví dụ giải thích cách chấm.

## 9 · Program — Toàn, 45 giây

*Nhắc nguồn trước khi đọc số.*

Các số trên trang này lấy từ Bảng 6 của bài báo Universal Transformers. Với tác vụ Program, tác giả báo cáo tỷ lệ đúng cả chuỗi là 12% ở LSTM, 29% ở Transformer và 63% ở UT. Đây là mốc để đối chiếu khi nhóm hoàn tất đánh giá. Báo cáo hiện chưa có số đo riêng của nhóm cho tác vụ này.

## 10 · Kết luận — Toàn, 45 giây

*Chỉ vào từng bài toán, kết thúc bằng câu hỏi cho phần demo.*

Kết quả phụ thuộc vào bài toán và cách đánh giá. Với Reverse, UT hội tụ sớm nhưng còn yếu trên chuỗi dài. Với bAbI, UT cố định cho lỗi thấp nhất, còn ACT giúp ta quan sát chi phí thay đổi theo số dữ kiện cần dùng. Với Program, nhóm còn cần kiểm chứng kết quả. Bây giờ mời Quang quay lại câu chuyện quả bóng. Nếu Mary đổi điểm đến, mô hình có đổi câu trả lời không?

## Chuyển sang demo · Quang, khoảng 60 giây trong phần hỏi đáp

Mở sẵn mục 4 của [quang_demo.ipynb](../notebooks/quang_demo.ipynb) sau khi nạp mô hình và các hàm. Chạy ví dụ gốc, chỉ vào cột dự đoán và giá trị Ponder (Q). Đổi `garden` thành `bedroom` ở cả câu di chuyển của Mary và `gold_answer`, rồi chạy lại. Đọc đúng kết quả hiện ra. Nếu mô hình sai, đối chiếu với đáp án và nhắc rằng một câu hỏi chỉ minh họa hành vi của mô hình.
