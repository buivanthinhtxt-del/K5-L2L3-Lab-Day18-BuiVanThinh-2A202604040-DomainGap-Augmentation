# Báo cáo Day 18

Mã số: 2A202604040
Link fork GitHub: https://github.com/buivanthinhtxt-del/K5-L2L3-Lab-Day18-BuiVanThinh-2A202604040-DomainGap-Augmentation
Nơi train và thiết bị (CPU/GPU): Máy cá nhân (Windows), GPU NVIDIA GeForce MX130 (2048 MiB)

## 1. Dữ liệu và rà nhãn

Kết quả rà nhãn từ lệnh `python scripts/lab.py labels`:
- `test_real` (24 ảnh): `105 car`, `28 person` — so với nhãn gán sẵn: giữ nguyên 133, chỉnh 0, thêm 0, xóa 10.
- `real_train` (30 ảnh): `135 car`, `9 person` — so với nhãn gán sẵn: giữ nguyên 144, chỉnh 0, thêm 0, xóa 33.

Lỗi phổ biến của nhãn YOLO26x gán sẵn là nhận nhầm phần phản chiếu nắp capo/gạt mưa ở mép dưới kính lái thành `car` (xuất hiện dày đặc ở `real_train` như `r045.jpg`, `r047.jpg`, `r069.jpg` và ở `test_real` như `r019.jpg`, `r030.jpg`), gán nhầm biển báo/trụ cứu hỏa/cọc đường thành `car` hoặc `person` (`r031.jpg`, `r033.jpg`, `r051.jpg`), và gán nhầm xe máy (`r015.jpg`) hoặc người đi xe đạp (`r029.jpg`, `r031.jpg`) vào hai lớp hợp lệ. Trường hợp khó quyết định là các vật thể nhỏ ở xa hoặc bị che khuất một phần như xe kẹt giữa hai người đi bộ trong `r024.jpg` hay người/xe ở rìa khung hình trong `r014.jpg`, cần đối chiếu diện tích tối thiểu 12×12 pixel và chỉ giữ khi nhận diện rõ là người đi bộ hoặc ô tô.

## 2. Baseline và domain gap

Domain gap (điểm AP50): 63.7

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 43.4 | 61.8 | 25.0 | 87.0 |
| synth_only | 33.5 | 42.1 | 24.9 | 97.2 |

Tính từ hàng `synth_only`: `97.2 - 33.5 = 63.7` điểm AP50. Khi chỉ train bằng ảnh mô phỏng CARLA (`synth_only`), mô hình đạt 97.2 AP50 trên tập kiểm tra mô phỏng nhưng tụt xuống chỉ còn 33.5 AP50 trên ảnh đường thật. Quan sát `results/synth_only_misses.jpg` cho thấy mô hình bỏ sót hàng loạt xe đỗ san sát, xe bị che khuất một phần và người đi bộ nhỏ ở xa (ví dụ trong `r028.jpg`, `r020.jpg` và `r015.jpg`). Nguyên nhân chính là ảnh CARLA có ánh sáng sạch, ít vật cản và chủ thể thường đứng riêng lẻ ở trung tâm, khác xa bối cảnh đông đúc, bóng râm gắt và che khuất nhiều lớp của ảnh giao thông thật.

## 3. Quá trình thử nghiệm

Các thử nghiệm đều giữ nguyên toàn bộ tập `real_train` (`real: 1`, 30 ảnh) và lấy mẫu ngẫu nhiên từ 448 ảnh CARLA trong `data/images/synth` (seed 0, `imgsz: 480`, `freeze: 10`), không loại thủ công bằng `synth_exclude.txt` để quan sát tác động thuần của số lượng và augmentation:

1. **`thu1` (30 thật + 200 synth, không augmentation):**
   - *Giả thuyết:* Bổ sung 200 ảnh mô phỏng vào 30 ảnh thật sẽ cung cấp thêm nhiều mẫu `person` và `car` để kéo AP50 thật lên so với `real_only`.
   - *Kết quả:* AP50 thật tăng từ 43.4 lên **51.4** (+8.0), trong đó `person` tăng mạnh từ 25.0 lên 36.5.
   - *Quyết định tiếp theo:* Thử giảm số ảnh synth xuống 100 (`thu2`) xem tỷ lệ thật/giả cân bằng hơn có giúp mô hình đỡ bị lệch về miền CARLA không.

2. **`thu2` (30 thật + 100 synth, không augmentation):**
   - *Giả thuyết:* Giảm `synth.count` từ 200 xuống 100 giúp 30 ảnh thật giữ trọng số cao hơn trong mỗi epoch, hạn chế domain shift.
   - *Kết quả:* AP50 thật tăng lên **53.5** (+10.1 so với `real_only`), `person` đạt mức cao nhất **41.6**, Recall đạt 51.9.
   - *Quyết định tiếp theo:* Kiểm chứng tác động riêng của augmentation đơn giản khi giữ mức trộn 200 synth ở `thu3` để so trực tiếp với `thu1`.

3. **`thu3` (30 thật + 200 synth + augmentation đơn giản `fliplr: 0.5, hsv_v: 0.4`):**
   - *Giả thuyết:* Lật ngang và biến đổi độ sáng giúp mô hình tăng đa dạng góc nhìn và thích nghi ánh sáng bóng râm ngoài đường thật.
   - *Kết quả:* So với `thu1` cùng 200 ảnh synth, AP50 thật tăng từ 51.4 lên **53.4** (+2.0), `car` đạt cao nhất **68.9** và Recall đạt **54.9**. Kiểm tra `results/thu3_batch.jpg` thấy box và vật thể sau biến đổi vẫn khớp sát, không bị méo nhãn.
   - *Quyết định tiếp theo:* Thử augmentation nâng cao (`thu4`) kết hợp chuyển phong cách FDA, dán thêm người (`paste_person`) và `mosaic`.

4. **`thu4` (30 thật + 200 synth + 200 offline `style: "fda"`, `paste_person: 2`, `mosaic: 0.5`, 500 bước):**
   - *Giả thuyết:* Chuyển phổ màu ảnh synth sang phong cách ảnh thật bằng FDA và dán thêm người sẽ giảm domain gap và tăng recall `person`.
   - *Kết quả:* AP50 thật giảm xuống **46.0**, đặc biệt `person` tụt về 25.8. Soát `results/thu4_augmented.jpg` thấy phép `fda` tạo ra quầng sáng trắng/lóa bất thường trên nền cảnh đêm CARLA, còn `paste_person` dán người nhỏ đè lên thân xe buýt hoặc giữa đường cao tốc thiếu bóng đổ tự nhiên, đồng thời nhân đôi tổng số ảnh nguồn synthetic lên 400/430 làm lấn át 30 ảnh thật.

## 4. Kết quả và kết luận

```text
| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 43.4 | 61.8 | 25.0 | 50.4 | 76.1 | 87.0 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 33.5 | 42.1 | 24.9 | 32.3 | 79.6 | 97.2 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 53.5 | 65.5 | 41.6 | 51.9 | 79.3 | 99.8 |
| thu3 | 30+200+0 | 400 | 480 | 10 | 53.4 | 68.9 | 37.8 | 54.9 | 74.5 | 99.5 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 51.4 | 66.2 | 36.5 | 50.4 | 81.7 | 99.8 |
| thu4 | 30+200+200 | 500 | 480 | 10 | 46.0 | 66.3 | 25.8 | 50.4 | 77.9 | 99.8 |
```

- **Cấu hình đã chọn:** `thu2` (trộn 30 ảnh thật với 100 ảnh synthetic, `iterations: 400`, `imgsz: 480`, `freeze: 10`).
- **Mức cải thiện:** `thu2` đạt **53.5 AP50 thật**, tăng **+10.1 điểm AP50** so với `real_only` (43.4) và tăng **+20.0 điểm AP50** so với `synth_only` (33.5); riêng lớp `person` tăng từ 25.0 lên 41.6 (+16.6 điểm). Cấu hình `thu3` đạt xấp xỉ (`53.4 AP50`, `car` cao hơn nhưng `person` thấp hơn).
- **Giới hạn của bằng chứng:** Việc so sánh và chọn cấu hình dựa trên cùng một tập `test_real` chỉ gồm 24 ảnh (và mỗi lượt chỉ chạy một lần với `seed: 0`), nên mức chênh lệch nhỏ (ví dụ 53.5 so với 53.4 giữa `thu2` và `thu3`) có thể chịu ảnh hưởng từ độ ngẫu nhiên khi lấy mẫu ảnh synthetic và huấn luyện. Cần đánh giá thêm trên tập kiểm tra độc lập lớn hơn và lặp lại nhiều seed để khẳng định độ ổn định.
