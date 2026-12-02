# Báo cáo Day 18

Mã số: HE172818 (kiểm tra lại theo mã số đăng ký)  
Link fork GitHub: [Bổ sung URL fork]  
Nơi train và thiết bị (CPU/GPU): Máy cá nhân, Windows, CPU AMD Ryzen 7 6800H; YOLO26n, Ultralytics 8.4.214.

## 1. Dữ liệu và rà nhãn

Bài lab sử dụng 30 ảnh thật để huấn luyện, 24 ảnh thật để so sánh các cấu hình và tối đa 448 ảnh mô phỏng để bổ sung dữ liệu. Hai lớp cần phát hiện là `car` và `person`. Nhãn ban đầu được tạo bằng YOLO26x và cần được rà lại theo guideline trước khi huấn luyện.

| Tập dữ liệu | Box giữ | Box chỉnh | Box thêm | Box xóa |
|---|---:|---:|---:|---:|
| real_train (30 ảnh) | 137 | 0 | 1 | 6 |
| test_real (24 ảnh) | 150 | 0 | 4 | 27 |

Khi rà nhãn, cần chú ý các lỗi như bỏ sót vật thể nhỏ, vật thể bị che khuất, gán thừa box hoặc gán người đang đi xe thành `person`. Một trường hợp khó quyết định là người bị che một phần hoặc người đang đi xe. Theo guideline, chỉ gán `person` cho người đi bộ hoặc đứng, bỏ người đang đi xe đạp hoặc xe máy. Với vật thể bị che khuất vẫn đủ điều kiện gán nhãn, box cần sát phần nhìn thấy, không tự suy đoán phần bị che. Vật thể nhỏ hơn khoảng 12×12 pixel cần được bỏ qua.

Dẫn chứng thực tế: [Bổ sung tên ảnh thứ nhất, lỗi và thao tác sửa]; [Bổ sung tên ảnh thứ hai, trường hợp khó và quyết định thực tế]. Số lượng box cần lấy từ kết quả lệnh `python scripts/lab.py labels`.

## 2. Baseline và domain gap

Domain gap (điểm AP50): 64.0

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 49.0 | 61.8 | 36.1 | 75.5 |
| synth_only | 35.8 | 47.3 | 24.2 | 99.8 |

Domain gap được tính bằng AP50 synth trừ AP50 thật của `synth_only`: 99.8 - 35.8 = 64.0 điểm. Kết quả cho thấy mô hình học tốt trên ảnh mô phỏng nhưng khả năng phát hiện trên ảnh thật giảm đáng kể. Dù sử dụng 448 ảnh synthetic, mô hình vẫn thấp hơn `real_only` 13.2 điểm AP50 trên ảnh thật. Recall của `synth_only` chỉ đạt 30.4%, trong khi precision đạt 89.4% tại ngưỡng confidence 0.25, cho thấy nhiều đối tượng thật chưa được phát hiện ở ngưỡng này.

Theo em, sự khác biệt có thể đến từ ánh sáng, màu sắc, kết cấu bề mặt, nhiễu và mức độ che khuất giữa ảnh mô phỏng và ảnh chụp thật. Đây là giả thuyết cần đối chiếu với ảnh thực tế chứ không phải nguyên nhân đã được kiểm chứng. Lớp `person` có AP50 thấp hơn `car` trên ảnh thật ở cả hai baseline nên cần chú ý khi bổ sung dữ liệu.

Dẫn chứng bỏ sót: [Bổ sung tên ảnh trong `results/synth_only_misses.jpg`, lớp đối tượng và vị trí khung đỏ; mô tả đặc điểm ảnh thật so với ảnh mô phỏng]. Khung đỏ biểu thị đối tượng bị bỏ sót, khung xanh là đối tượng tìm được và khung vàng là dự đoán.

## 3. Quá trình thử nghiệm

Các lượt đã có kết quả sử dụng YOLO26n với mục tiêu 400 bước, `imgsz=480` và `freeze=10`. Số lượng synthetic được thay đổi giữa 200 và 100 ảnh, giữ 30 ảnh thật. Log hiện có không ghi nhận điều kiện lọc synthetic cụ thể (đêm, mưa, sương mù, số vật thể hoặc danh sách loại ảnh); cần đối chiếu `experiments/*.json` để xác nhận trước khi nộp. Các lượt dưới đây chưa bật augmentation đơn giản hoặc nâng cao theo cấu hình huấn luyện trong log.

**Thử nghiệm 1 – thu1 (seed 0):** Giả thuyết là thêm 200 ảnh mô phỏng vào 30 ảnh thật có thể giúp mô hình học được nhiều tình huống hơn. Lượt này sử dụng 230 ảnh, train 14 epoch và đạt AP50 thật 50.5, cao hơn baseline 1.5 điểm. AP50 car đạt 64.7 và person đạt 36.2. Kết quả cải thiện chủ yếu ở lớp car; vì vậy em chọn giảm số ảnh synthetic trong lượt tiếp theo để kiểm tra ảnh hưởng của tỷ lệ trộn.

**Thử nghiệm 2 – thu2 (seed 0):** Giảm số ảnh synthetic từ 200 xuống 100, giữ nguyên 30 ảnh thật và các tham số chính. Lượt này sử dụng 130 ảnh, train 24 epoch, đạt AP50 thật 52.0, cao hơn thu1 seed 0 là 1.5 điểm và cao hơn real_only 3.0 điểm. AP50 person tăng từ 36.2 lên 39.6, trong khi car giảm nhẹ từ 64.7 xuống 64.4. Kết quả cho thấy việc tăng tỷ trọng ảnh thật có thể có lợi trong lần thử này. Bước tiếp theo nên giữ cấu hình thu2 và thử riêng phép lật ngang để đánh giá augmentation đơn giản.

**Chạy lại thu1 (seed 1):** Giả thuyết là thay đổi seed có thể ảnh hưởng đến nhóm ảnh synthetic được lấy mẫu và quá trình huấn luyện. Giữ nguyên số lượng 30 ảnh thật, 200 ảnh synthetic và các tham số chính, chỉ đổi seed từ 0 sang 1. AP50 thật tăng từ 50.5 lên 53.2 (2.7 điểm), AP50 car đạt 66.1, person đạt 40.4. Precision tăng từ 74.5 lên 77.4, nhưng recall giảm từ 52.9 xuống 52.2. Kết quả cho thấy chất lượng có thể thay đổi theo seed; chưa thể kết luận 200 ảnh synthetic luôn tốt hơn 100 ảnh vì hai cấu hình tốt nhất hiện được chạy với seed khác nhau. Lượt chạy lại cùng tên ghi đè kết quả thu1 trước đó.

**Thử nghiệm 3 – augmentation đơn giản (đề xuất, chưa có kết quả):** Từ thu2, chỉ bật `augment.fliplr=0.5`, giữ nguyên số ảnh và các tham số còn lại. Giả thuyết là lật ngang giúp đa dạng hướng xuất hiện của vật thể mà vẫn giữ được nội dung chính. Cần ghi AP50, so sánh với thu2 và kiểm tra `results/thu3_batch.jpg` sau khi chạy. [Bổ sung kết quả, tên ảnh và nhận xét box thực tế.]

**Thử nghiệm 4 – augmentation nâng cao (đề xuất, chưa có kết quả):** Từ thu2, chỉ bật `augment.mosaic=0.5`. Giả thuyết là ghép nhiều ảnh có thể tăng tính đa dạng về bố cục và kích thước vật thể, đặc biệt với lớp person. Cần so sánh AP50 với thu2 để tách tác động của mosaic và kiểm tra vật thể có bị cắt hoặc quá nhỏ, box còn khớp phần nhìn thấy hay không. [Bổ sung kết quả, tên ảnh và nhận xét từ `results/thu4_batch.jpg`.]

## 4. Kết quả và kết luận

Bảng dưới đây được tổng hợp từ các kết quả cuối cùng của từng tên thử nghiệm trong log (thu1 dùng seed 1, thay cho kết quả seed 0 đã bị ghi đè).

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 49.0 | 61.8 | 36.1 | 52.2 | 69.9 | 75.5 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 35.8 | 47.3 | 24.2 | 30.4 | 89.4 | 99.8 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 53.2 | 66.1 | 40.4 | 52.2 | 77.4 | 98.0 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 52.0 | 64.4 | 39.6 | 53.6 | 75.5 | 99.8 |

Trong các lượt đã có kết quả, em tạm chọn cấu hình thu1 với seed 1, gồm 30 ảnh thật và 200 ảnh mô phỏng. Cấu hình này đạt AP50 thật 53.2, tăng 4.2 điểm so với real_only (49.0). AP50 car tăng 4.3 điểm và person cũng tăng 4.3 điểm. Precision đạt 77.4%, tăng 7.5 điểm phần trăm so với baseline; tuy nhiên recall vẫn là 52.2%, nên chưa thể kết luận mô hình đã giảm số lượng bỏ sót tại ngưỡng confidence 0.25.

Qua bài lab, em nhận thấy dữ liệu mô phỏng có thể hỗ trợ huấn luyện khi kết hợp với ảnh thật, nhưng chỉ sử dụng synthetic chưa đủ để khắc phục domain gap. Số lượng dữ liệu lớn không đồng nghĩa với kết quả tốt hơn nếu phân bố dữ liệu khác với môi trường thực tế. Việc lựa chọn cấu hình cũng chịu ảnh hưởng của seed và nhóm ảnh được lấy mẫu.

Một hạn chế là tất cả cấu hình đều được so sánh trên cùng 24 ảnh thật. Việc thử nhiều cấu hình rồi chọn điểm cao nhất trên tập này có thể làm kết quả thiên lệch theo tập đánh giá; chưa thể khẳng định cấu hình đã chọn sẽ tốt tương tự trên ảnh thật mới. Nếu có thêm thời gian, em sẽ đánh giá trên tập ảnh thật độc lập, chạy nhiều seed và báo cáo trung bình cùng độ dao động của AP50.

Kết luận hiện tại là tạm thời vì còn thiếu hai lượt augmentation theo yêu cầu của GUIDE.md. Sau khi hoàn thành, cần chạy lại `python scripts/lab.py compare`, thay bảng bằng kết quả mới, cập nhật cấu hình tốt nhất và chạy `python scripts/lab.py check`.
