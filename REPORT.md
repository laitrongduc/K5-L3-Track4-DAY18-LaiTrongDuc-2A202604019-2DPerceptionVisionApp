# GaugeWatch — Đọc đồng hồ áp suất kim & cảnh báo quá áp

## 1. Ý tưởng

GaugeWatch hỗ trợ kỹ thuật viên vận hành phòng nồi hơi hoặc hệ thống khí nén đọc chỉ số các đồng hồ áp suất cơ (thang đo 0–100 PSI) từ ảnh chụp hoặc video tuần tra, quy đổi sang BAR và tự động bật cảnh báo quá áp khi vượt ngưỡng an toàn (>= 80 PSI).

App được xem là "dùng được" trên các trạm chưa từng thấy khi đồng thời đạt:
- Sai số đọc áp suất trên đồng hồ phát hiện được: MAE <= 3.0 PSI (tương đương <= 3% toàn thang đo).
- Cảnh báo quá áp (>= 80 PSI): Recall >= 0.90 (ưu tiên không bỏ sót quá áp) và Precision >= 0.85 để hạn chế báo động giả.

## 2. Dữ liệu (data card)

- Nguồn và tính minh bạch: 100% dữ liệu là ảnh tổng hợp (synthetic, 640x480 JPEG) tự sinh có kiểm soát bằng [src/generate_dataset.py](src/generate_dataset.py) với `seed=42`, không sử dụng ảnh tải sẵn. Vì là dữ liệu tự tổng hợp, bộ dữ liệu không chứa khuôn mặt, người hay biển số xe (không có vấn đề riêng tư) và dùng giấy phép mở MIT/CC0 trong repo này.
- Đa dạng và ảnh âm tính khó: Thiết kế 10 trạm độc lập (`station_01` đến `station_10`) với nền công nghiệp khác nhau (thép xước, tường sơn xanh, bê tông, tủ an toàn vàng, khung máy xanh đậm, gạch men, giàn ống rỉ sét, hầm tối, tủ thép ngoài trời ngược sáng, phòng tuabin thiếu sáng), màu mặt đồng hồ, kiểu kim (nhọn, đối trọng, kim đỏ mảnh, kim trắng mảnh), góc quét thang đo (240–280 độ), phối cảnh nghiêng, bóng đổ, lóa kính, vết bẩn che khuất, nhiễu cảm biến và 1–2 đồng hồ mỗi khung hình. Mỗi trạm có 10% ảnh âm tính khó (0 đồng hồ) chỉ chứa vật tròn dễ gây nhầm như mặt bích bắt bu-lông, tay quay van tròn và biển báo tròn.
- Phân bố nhãn và chia tập theo nguồn (không rò rỉ): Toàn bộ ảnh của cùng một trạm chỉ nằm trong đúng một tập, tách biệt hoàn toàn trước mọi bước augmentation.

| Tập | Trạm (nguồn) | Số ảnh | Ảnh âm tính khó | Tổng đồng hồ | Ca quá áp (>= 80 PSI) |
|---|---|---:|---:|---:|---:|
| train | station_01 .. station_06 (6 trạm) | 360 | 36 | 372 | 134 (36.0%) |
| val | station_07, station_08 (2 trạm) | 80 | 8 | 89 | 31 (34.8%) |
| test | station_09, station_10 (2 trạm) | 80 | 8 | 88 | 33 (37.5%) |

- Gán nhãn và soát nhãn: Mỗi đồng hồ có 1 bounding box và 4 keypoint theo thứ tự cố định (`center`, `scale_min` tại 0 PSI, `scale_max` tại 100 PSI, `tip` tại đầu mũi kim), tính trực tiếp qua ma trận biến đổi phối cảnh `cv2.getPerspectiveTransform` khi ghép lên nền. Script [src/verify_labels.py](src/verify_labels.py) tự động kiểm tra 100% ảnh ở cả 3 tập: xác nhận không giao trạm giữa train/val/test, mọi tọa độ nằm trong `[0, 1]`, cờ visibility đúng, độ lệch góc 2D do chiếu phối cảnh so với PSI chuẩn có trung bình 0.88 PSI (tối đa 5.37 PSI), và xuất ảnh kiểm nhãn trực quan tại [docs/label-check.png](docs/label-check.png).

![Kiểm tra trực quan nhãn trên train, val và test](docs/label-check.png)

## 3. Model và train

Bài toán được giải bằng quy trình 2 tầng (Top-Down 2D Perception) chạy gọn trên CPU (AMD Ryzen 5 3550H, không GPU):

- Tầng 1 — Phát hiện đồng hồ (`models/detector.pt`, 5.7 MB): Fine-tune `yolo26n-pose.pt` trong 18 epoch (`imgsz=256`, `batch=16`, AdamW tự động `lr=0.002`, `seed=0`), thời gian train 563.7 giây (~9.4 phút). Bắt buộc tắt lật ngang và lật dọc (`fliplr=0.0`, `flipud=0.0`) vì đồng hồ áp suất luôn tăng theo chiều kim đồng hồ; lật ảnh làm đảo ngược chiều đọc và sai hoàn toàn công thức góc. Log lưu ở [docs/train-log-detector.csv](docs/train-log-detector.csv).
- Lý do bổ sung tầng 2: Khi kiểm tra riêng tầng 1 trên `val`, dù Ultralytics báo `Pose mAP50 = 0.995` (do 3 điểm cố định `center`, `0`, `100` bám khung box tốt), điểm mũi kim `tip` bị sụp về giá trị trung bình (~65–75 PSI) vì ở `imgsz=256` kim đồng hồ chỉ rộng 1–2 px, khiến `val PSI MAE = 25.86 PSI` và `Overpressure Recall = 0.000`.
- Tầng 2 — Tinh chỉnh 4 keypoint trên vùng cắt (`models/keypoint_net.pt`, 12.9 MB): Mạng `GaugeKeypointNet` ([src/keypoint_net.py](src/keypoint_net.py)) dùng backbone `ResNet18` pretrained cắt đến `layer3` (bỏ `layer4` để giảm còn ~2.9M tham số) + bộ giải mã FPN tạo 4 heatmap 32x32 + lớp Soft-Argmax khả vi (DSNT) kết hợp hàm mất mát Smooth L1 (trọng số 2.5x cho `tip`) và KL-divergence với Gaussian 2D. Đầu vào là vùng cắt vuông 128x128 quanh bounding box của tầng 1 (padding 12%) giúp kim đồng hồ rõ nét gấp ~3 lần. Train 30 epoch (`batch=32`, AdamW `lr=1e-3`, CosineAnnealingLR, `seed=42`) trong 654.6 giây (~10.9 phút) với augmentation phù hợp bài toán (xoay đồng thời ảnh và keypoint trong [-22, +22] độ, biến thiên sáng/gamma, lóa chéo, che khuất cục bộ, mờ và nhiễu; vẫn tuyệt đối không lật ảnh). Log từng epoch lưu ở [docs/train-log.csv](docs/train-log.csv).
- Chọn ngưỡng trên `val`: Quét ngưỡng `conf` từ 0.15 đến 0.75 trên tập `val` bằng [src/select_threshold.py](src/select_threshold.py) (bảng đầy đủ tại [docs/val-threshold-sweep.csv](docs/val-threshold-sweep.csv)). Ở `conf = 0.45`, số báo nhầm trên ảnh âm tính khó giảm từ 2 xuống 1, Detection Precision tăng lên 0.9778, Detection Recall giữ 0.9888, PSI MAE = 1.022 PSI, Overpressure Recall = 0.9677 và Precision = 0.9677. Chốt ngưỡng `0.45` lưu tại [models/conf.txt](models/conf.txt) và kích thước suy luận `256` tại [models/imgsz.txt](models/imgsz.txt) trước khi mở tập `test`.

## 4. Đo trung thực

Kết quả test: Overpressure Recall = 0.576, Precision = 0.864, PSI MAE = 5.97 PSI, Box mAP50 = 0.929

Sau khi khóa hoàn toàn trọng số (`models/detector.pt`, `models/keypoint_net.pt`) và ngưỡng (`models/conf.txt = 0.45`) trên `val`, mô hình được đo duy nhất một lượt trên tập `test` gồm 80 ảnh (88 đồng hồ, 33 ca quá áp, 8 ảnh âm tính khó) thuộc 2 trạm hoàn toàn chưa thấy (`station_09`, `station_10`). Log đầy đủ lưu tại [docs/test-metrics.txt](docs/test-metrics.txt).

| Chỉ số trên test (conf = 0.45, IoU >= 0.5) | Toàn bộ test | station_09 (ngược sáng, lóa, kim trắng) | station_10 (hầm tối, nhiễu, đồng hồ nhỏ) |
|---|---:|---:|---:|
| Số ảnh / số đồng hồ | 80 / 88 | 40 / 39 | 40 / 49 |
| Detection Precision / Recall | 0.969 / 0.705 | 1.000 / 1.000 | 0.920 / 0.469 |
| PSI MAE / Median AE (trên 62 ca khớp) | 5.97 / 2.05 PSI | 8.63 PSI | 1.48 PSI |
| Within-5-PSI / RMSE | 72.6% / 13.10 PSI | — | — |
| Overpressure Recall / Precision | 0.576 / 0.864 | 0.857 / 0.800 | 0.368 / 1.000 |
| Độ trễ CPU trung bình | 51.2 ms/ảnh | — | — |

Đối chiếu mục tiêu ban đầu: App đạt Overpressure Precision (0.864 >= 0.85) và sai số trung vị tốt (Median AE = 2.05 PSI <= 3.0 PSI; riêng `station_10` khi phát hiện được đồng hồ đạt MAE = 1.48 PSI), nhưng **chưa đạt** mục tiêu Overpressure Recall (0.576 < 0.90) và Mean PSI MAE (5.97 > 3.0 PSI) khi sang điều kiện khắc nghiệt hơn nhiều so với `train`/`val`.

Phân tích 4 lỗi thật đại diện trên tập test (trong tổng số 51 sự kiện lỗi ghi nhận ở [docs/test-metrics.txt](docs/test-metrics.txt)):

1. Bỏ sót đồng hồ đang quá áp ở phòng tối (`station_10_0003.jpg`, FN, GT = 93.8 PSI): Nền bê tông tối nhiễu cao kết hợp mờ chuyển động, viền đồng hồ tối và vệt lóa chéo lớn làm tầng 1 (`YOLO26n-Pose` train với `hsv_v=0.1, scale=0.1`) bỏ sót hoàn toàn đồng hồ (conf < 0.45). Đây là nguyên nhân chính khiến `station_10` chỉ đạt Detection Recall 0.469 (26/49 đồng hồ bị sót).

![Lỗi 1: Bỏ sót đồng hồ quá áp ở trạm tối nhiễu](docs/errors/error_01_missed_gauge.png)

2. Báo nhầm trên ảnh âm tính khó (`station_10_0006.jpg`, Hard-Negative FP, conf = 0.53, đọc 55.2 PSI): Tay quay van tròn màu xanh có 5 nan tỏa ra từ trục tâm trên nền nhiễu tối giống cấu trúc viền tròn + kim của đồng hồ ở độ phân giải 256 px, nên tầng 1 báo nhầm và tầng 2 bám vào một nan van để đọc ra 55.2 PSI.

![Lỗi 2: Báo nhầm tay quay van tròn là đồng hồ](docs/errors/error_02_false_positive.png)

3. Bỏ sót quá áp do lóa kính cắt qua kim trắng mảnh (`station_09_0008.jpg`, Missed Overpressure, GT = 93.0 PSI, Pred = 32.9 PSI, sai 60.1 PSI): Tầng 1 phát hiện đúng khung, tầng 2 định vị chuẩn 3 điểm `center`, `0`, `100`, nhưng dải lóa trắng chéo ở góc 11 giờ sáng và rộng hơn chiếc kim trắng mảnh đang chỉ ở góc 4 giờ 30, khiến heatmap `tip` nhảy sang mép vệt lóa và đọc nhầm thành 32.9 PSI.

![Lỗi 3: Lóa kính trắng kéo lệch điểm mũi kim gây sót quá áp](docs/errors/error_03_missed_overpressure.png)

4. Báo nhầm quá áp do vệt lóa cắt ngang thân kim (`station_09_0006.jpg`, False Overpressure, GT = 74.8 PSI, Pred = 89.1 PSI, sai 14.3 PSI): Vệt lóa chéo cắt đứt đoạn giữa của kim trắng (đang ở vùng WARNING 74.8 PSI) và hắt sáng xuống vùng đỏ 90–100 PSI, kéo điểm soft-argmax `tip` lệch xuống dưới vượt ngưỡng 80 PSI.

![Lỗi 4: Lóa kính làm lệch đầu kim từ vùng cảnh báo sang quá áp](docs/errors/error_04_false_overpressure.png)

Giới hạn của phép đo: Tập test chỉ gồm 80 ảnh tổng hợp từ 2 trạm (`station_09`, `station_10`); kết quả chưa phản ánh đầy đủ điều kiện ánh sáng, phản xạ kính và hình dạng kim của đồng hồ cơ ngoài nhà máy thật. Ngoài ra, góc đọc hiện tính trực tiếp trên ảnh 2D chưa khử phối cảnh (perspective rectification), nên ảnh chụp nghiêng mạnh có sẵn sai số hình học nền (~0.9–5.4 PSI).

## 5. App

App được xây dựng theo kiến trúc 3 lớp rõ ràng:
- Lớp Model ([src/inference.py](src/inference.py)): Tầng 1 `YOLO26n-Pose` phát hiện tất cả đồng hồ trong khung hình theo ngưỡng `models/conf.txt`, sau đó tầng 2 `GaugeKeypointNet` cắt vùng 128x128 từng đồng hồ để tinh chỉnh 4 keypoint.
- Lớp Luật ([src/geometry.py](src/geometry.py)): Quy đổi 4 keypoint thành góc thuận chiều kim đồng hồ quanh tâm `center` (bất biến với góc xoay camera), nội suy tuyến tính ra PSI và BAR, phân loại 3 mức `NORMAL` (< 65 PSI), `WARNING` (65–79.9 PSI) và `OVERPRESSURE` (>= 80 PSI). Trên luồng video, app dùng bộ lọc `TemporalAlertFilter` kết hợp trung vị trượt 5 frame cho PSI và trễ hysteresis (bật cảnh báo sau `N = 3` frame liên tiếp quá áp, tắt sau `M = 5` frame liên tiếp an toàn) để chống nhấp nháy khi gặp nhiễu hoặc che khuất thoáng qua.
- Lớp Giao diện ([src/app.py](src/app.py)): Hỗ trợ cả giao diện web Gradio (2 tab: kiểm tra ảnh đơn với bảng chỉ số + chỉnh ngưỡng, và giám sát video chống nhấp nháy) lẫn chế độ dòng lệnh CLI (`--image`, `--video`) để chạy nhanh không cần trình duyệt.

Trên video tuần tra mẫu 72 frame có 1 frame nhiễu quá áp đơn lẻ và 2 frame lóa/che khuất thoáng qua ([docs/demo/inspection_input.mp4](docs/demo/inspection_input.mp4)), bộ lọc chống nhấp nháy giảm số lần bật/tắt cảnh báo từ 8 lần (cảnh báo thô theo từng frame) xuống còn 4 lần ổn định.

Demo: docs/demo.gif

![Demo hoạt động của GaugeWatch gồm video chống nhấp nháy, ca khó và ca lỗi thật](docs/demo.gif)

![Xem trước kết quả chạy app trên 4 ảnh test đại diện](docs/demo/app-preview.png)

## 6. Thử nghiệm thêm (tuỳ chọn)

So sánh công bằng trên cùng tập `val` (`station_07`, `station_08`, 80 ảnh, 89 đồng hồ, `conf = 0.40`, `imgsz = 256`), mỗi bước chỉ thay đổi đúng một yếu tố. Bảng nguồn lưu ở [docs/experiments-val.csv](docs/experiments-val.csv).

| Phiên bản | Thay đổi | Val Box mAP50 | Val PSI MAE | Val Overpressure Recall | Val Overpressure Precision | Độ trễ CPU |
|---|---|---:|---:|---:|---:|---:|
| 1stage_yolo26n_pose | Chỉ dùng YOLO26n-Pose (imgsz=256, 18 ep, fliplr=0) | 0.9952 | 25.86 PSI | 0.0000 | 0.0000 | 30.1 ms |
| 2stage_kpt_base | Thêm tầng 2 ResNet18-FPN-DSNT (128x128, 30 ep, chỉ jitter box) | 0.9952 | 1.10 PSI | 0.9677 | 1.0000 | 48.1 ms |
| 2stage_kpt_aug (chọn) | Thêm augmentation miền (xoay +-22 độ, sáng, lóa, che, mờ/nhiễu) | 0.9952 | 1.02 PSI | 0.9677 | 0.9677 | 50.6 ms |

Nhận xét: Chuyển từ 1 tầng sang 2 tầng giải quyết triệt để lỗi sụp điểm mũi kim (MAE giảm từ 25.86 xuống 1.10 PSI, Overpressure Recall tăng từ 0.000 lên 0.968) mà tổng độ trễ CPU chỉ tăng thêm ~18–20 ms (~20 FPS). Bổ sung augmentation miền trên tầng 2 tiếp tục giảm `val_loss` từ 0.0255 xuống 0.0145 và hạ `val PSI MAE` từ 1.10 xuống 1.02 PSI nên được chọn làm mô hình cuối.

## 7. Hạn chế và bước tiếp

Hạn chế lớn nhất hiện nay nằm ở 4 điểm:
1. Khoảng cách dữ liệu tổng hợp — thực tế (domain gap): Mô hình chưa được huấn luyện hay kiểm định trên ảnh chụp điện thoại của đồng hồ cơ thật ngoài nhà máy (nơi có phản chiếu môi trường phức tạp, kính trầy xước và nhiều kiểu kim/đơn vị khác nhau).
2. Tầng 1 nhạy với thiếu sáng và đồng hồ nhỏ: Do `YOLO26n-Pose` chỉ train với `imgsz=256`, `hsv_v=0.1` và `scale=0.1`, tỷ lệ bỏ sót ở trạm tối `station_10` lên đến 53% (26/49 đồng hồ).
3. Tầng 2 bị nhiễu bởi lóa kính trắng trên nền mặt tối kim trắng mảnh (`station_09`), gây các sai số ngoại lai lớn (RMSE = 13.10 PSI dù Median AE chỉ 2.05 PSI).
4. Chưa hỗ trợ đồng hồ thang đo phi tuyến, đồng hồ dải áp suất khác 0–100 PSI hoặc góc chụp nghiêng rất gắt (chưa nắn thẳng mặt đồng hồ về hình tròn).

Nếu có thêm một tuần, thứ tự ưu tiên sẽ là:
- Tự chụp thêm tối thiểu 3 buổi đồng hồ thật tại phòng thí nghiệm/xưởng (chia theo địa điểm/buổi chụp) để fine-tune hỗn hợp dữ liệu thật + tổng hợp và đo trên tập test ảnh thật.
- Train lại tầng 1 với `imgsz=320–416`, tăng augmentation tối/scale (`hsv_v=0.5`, `scale=0.45`, `mosaic=0.5`) và tăng tỷ lệ ảnh âm tính khó có van tròn/mặt bích để xử lý lỗi `station_10`.
- Bổ sung phân đoạn (segmentation) thân kim hoặc ước lượng trực tiếp hướng kim bằng góc tròn `(sin θ, cos θ)` kết hợp nắn phối cảnh từ viền elip của vành đồng hồ để triệt tiêu lỗi lóa trắng và góc nghiêng.

## 8. Cách chạy lại

Mọi tệp cần thiết đều đã lưu sẵn trong repo (mỗi tệp nhỏ hơn 50 MB):
- Dữ liệu và cấu hình: `dataset/data.yaml`, `dataset/metadata.csv`
- Trọng số mô hình: `models/detector.pt` (5.7 MB), `models/keypoint_net.pt` (12.9 MB)
- Cấu hình ngưỡng và kích thước: `models/conf.txt` (`0.45`), `models/imgsz.txt` (`256`)
- Log train và đo: `docs/train-log-detector.csv`, `docs/train-log.csv`, `docs/experiments-val.csv`, `docs/val-threshold-sweep.csv`, `docs/test-metrics.txt`

Chạy mọi lệnh sau từ thư mục gốc của repo (Python >= 3.10).

Cài đặt môi trường (CPU-only PyTorch để cài nhanh và nhẹ):

```sh
python -m venv .venv
.venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
.venv/bin/python -m pip install -r requirements.txt
```

Chạy app trực tiếp với trọng số đã lưu sẵn (giao diện web Gradio hoặc CLI):

```sh
# 1. Mở giao diện web Gradio tại http://127.0.0.1:7860
.venv/bin/python src/app.py

# 2. Chạy nhanh qua CLI trên một ảnh test
.venv/bin/python src/app.py --image dataset/images/test/station_09_0000.jpg --out runs/cli_out.png

# 3. Chạy qua CLI trên video mẫu có lọc chống nhấp nháy (N=3, M=5)
.venv/bin/python src/app.py --video docs/demo/inspection_input.mp4 --out runs/cli_video_out.mp4
```

Tái tạo toàn bộ pipeline từ đầu (sinh dữ liệu, kiểm nhãn, train, chọn ngưỡng, đo test và tạo demo):

```sh
.venv/bin/python src/generate_dataset.py
.venv/bin/python src/verify_labels.py
.venv/bin/python src/train.py --exp base --epochs 18 --batch 16
cp runs/pose/exp_base/weights/best.pt models/detector.pt
.venv/bin/python src/train_keypoints.py --exp aug --epochs 30 --batch 32
cp runs/keypoints/exp_aug/weights/best.pt models/keypoint_net.pt
.venv/bin/python src/select_threshold.py --weights models/detector.pt --kpt-weights models/keypoint_net.pt --imgsz 256
.venv/bin/python src/evaluate.py --weights models/detector.pt --kpt-weights models/keypoint_net.pt --split test --imgsz 256 --save-report docs/test-metrics.txt --save-errors docs/errors
.venv/bin/python src/make_demo.py
```

Kiểm tra định dạng bài nộp và unit test:

```sh
.venv/bin/python verify.py
.venv/bin/python -m unittest discover -s tests -v
```
