# Báo cáo Day 19 · Active learning


## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt`.
- **Số ảnh test và số box theo từng lớp:** 30 ảnh; 88 `car`, 8 `truck`, 12 `pedestrian`.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:** Danh sách `selections/round0.txt` khớp với đầu ra của `tools/al.py init --seed 42`, gồm 20 ảnh từ 7 đoạn ghi. Lấy ảnh từ nhiều đoạn giúp vòng đầu không tập trung vào một cảnh; seed cố định cho phép tái tạo danh sách.
- **Quy ước tôi tự thêm khi gán nhãn:** Không có quy ước bổ sung được ghi lại; chuẩn tham chiếu là `docs/GUIDELINE.md`.

## 2. Kết quả từng phase

Bảng lấy từ `results/summary.md`. Cả bốn kết quả đo trên cùng 30 ảnh test đã chốt. Ba vòng train dùng cùng cấu hình, mỗi vòng khởi tạo từ `yolo26n.pt` và học trên toàn bộ ảnh đã gán đến vòng đó.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.655 | 0.827 | 0.750 | 0.786 | 0.832 | 0.344 | 0.788 |
| round0 | 20 | 0.626 | 0.861 | 0.806 | 0.833 | 0.900 | 0.436 | 0.540 |
| round1 | 35 | 0.662 | 0.811 | 0.796 | 0.804 | 0.910 | 0.339 | 0.737 |
| round2 | 50 | 0.705 | 0.802 | 0.824 | 0.813 | 0.904 | 0.489 | 0.721 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15/15 | 52 / 10 / 0 / 12 / 3 | `d19_250.jpg` (0,9444): hai xe gần nổi bật, còn các xe bên phải ở xa và một phần khuất sau cột đèn. Kích thước nhỏ và phần bị khuất có thể làm các dự đoán ở vùng đó kém chắc chắn. |
| round2 | 15/15 | 47 / 2 / 0 / 3 / 7 | `d19_237.jpg` (0,7766): đường có bóng cây đậm, nhiều xe xa và có xe sát hoặc bị cắt bởi mép ảnh. Chênh lệch sáng tối và phần thân xe nhìn thấy ít có thể làm model khó nhận diện. |

Điểm bất định lấy từ `results/round0/scores.csv` và `results/round1/scores.csv`, theo thứ tự. Hai ảnh nằm trong `data/pool/images/`. Điểm là của cả ảnh, không chỉ ra box nào gây bất định.

## 4. Phân tích

- **So sánh với baseline COCO:** mAP50 giảm từ 65,5% xuống 62,6% ở vòng 0, rồi tăng lên 66,2% ở vòng 1 và 70,5% ở vòng 2. So với baseline, vòng 2 tăng 4,99 điểm phần trăm. AP50 của `car` tăng 7,21 điểm, `truck` tăng 14,49 điểm, còn `pedestrian` giảm 6,72 điểm (hiệu tính từ `metrics.json` trước khi làm tròn).
- **Khác biệt theo lớp:** `truck` tăng nhiều nhất so với baseline, nhưng vẫn có AP50 thấp nhất ở vòng 2 (48,9%). `pedestrian` là lớp duy nhất giảm so với baseline. Tập train vòng 2 có 150 box `car` nhưng chỉ 16 box `pedestrian` và 16 box `truck`. Số ví dụ ít là một giả thuyết cho việc học các lớp này chưa ổn định; riêng bộ test có 8 box `truck` và 12 box `pedestrian`, nên vài dự đoán cũng có thể làm điểm theo lớp thay đổi đáng kể.
- **Bỏ sót — `d19_042.jpg`:** nhãn test có `pedestrian` ở vỉa hè bên phải, tại box `(368, 132)–(380, 166)`, nhưng CSV vòng 2 không có dự đoán `pedestrian` nào ở ảnh này tại ngưỡng tin cậy 0,25. Người nhỏ và nằm trong vùng tối cạnh hàng cây; độ tương phản thấp có thể là một nguyên nhân. CSV không cho biết có dự đoán dưới ngưỡng hay không.
- **Nhận nhầm — `d19_024.jpg`:** một box dự đoán `car` (tin cậy 0,7634) trùng với box nhãn test `truck` bên trái ảnh (IoU khoảng 0,923). Đây là lỗi lớp theo nhãn đã chốt, dù vị trí box khá sát. Xe ở xa và phần thân khó phân biệt giữa các xe đỗ san sát; đó là một giả thuyết cho nhầm `car`/`truck`.
- **Ảnh chọn ở các vòng:** vòng 0 rải ảnh theo đoạn ghi; vòng 1–2 ưu tiên ảnh model dự đoán kém chắc chắn. Nhãn gợi ý giúp giữ nguyên nhiều box (52 ở vòng 1, 47 ở vòng 2), nhưng vẫn cần rà toàn ảnh để thêm box bị sót và xóa box thừa. Vì số ảnh train cũng tăng qua từng vòng, kết quả này chưa tách được lợi ích của cách chọn ảnh khỏi lợi ích của việc có thêm dữ liệu.

Hai lỗi trên được đối chiếu giữa `results/round2/test_predictions.csv`, `labels/test.xml` và ảnh trong `data/test/images/`. Ngưỡng 0,25 dùng để đọc CSV; AP50 còn tính dự đoán dưới ngưỡng này.

## 5. Giới hạn

- **Giới hạn của bộ test:** 30 ảnh từ ba đoạn ghi cho phép so sánh các vòng trên cùng dữ liệu, nhưng không đại diện cho mọi tuyến đường, ánh sáng hay mật độ giao thông. Các ảnh trong một đoạn có thể giống nhau; chưa thể suy ra mức cải thiện trên đoạn ghi mới từ kết quả này.
- **Điểm dừng và hướng tiếp theo:** Bài dừng ở vòng 2 vì đã hoàn thành các vòng bắt buộc; vòng 3 là tùy chọn. Nếu có thêm hai giờ, một thử nghiệm tiếp theo là tạo hai nhánh từ tập train vòng 2: một nhánh dùng 15 ảnh model đã chọn cho vòng 3, nhánh kia lấy 15 ảnh ngẫu nhiên hợp lệ từ pool còn lại. Duyệt nhãn theo cùng hướng dẫn, giữ nguyên weight khởi tạo và cấu hình, rồi so sánh AP50 từng lớp trên cùng bộ test mà không sửa nhãn test.
