# Bốn bảng kèm hình Chương 4 và Chương 5

Số thực thể là thực thể stereo được giữ lại sau khi loại khung ngoài ảnh, cặp không ghép được và độ sâu không dương. Nguồn chia tập: `outputs/spiw/fat_labels/fat_prepared/fat_manifest.json`. Nguồn bóc tách và phân tầng: `results/ablation_metrics.csv`, `results/stratified_metrics.csv`.

## Bảng 4.1. Quy ước phân chia FAT

| Tập | Location | Cảnh (single và mixed cùng location) | Cặp stereo | Thực thể | Khung rỗng | Luồng đánh giá |
|---|---|---|---:|---:|---:|---|
| Train | 0, 1, 2 | kitchen, kitedemo, temple | 36.900 | 117.503 | 562 | Không đánh giá |
| Validation | 3 | kitchen_3, kitedemo_3, temple_3 | 12.300 | 38.655 | 144 | Tập đầy đủ khi chọn checkpoint. Tập con 339 khung / 1.132 thực thể chỉ dùng cho RQ2–RQ4 |
| Test | 4 | kitchen_4, kitedemo_4, temple_4 | 12.300 | 40.068 | 143 | Kết quả chính, 12.300 khung, paper-recipe |

## Bảng 5.1. Bóc tách bộ giải trên 339 khung location 3

Cùng dự đoán của Aniso 16 epoch. Không có mô hình train riêng cho từng loss. Cột IoU là tỷ lệ cặp đã ghép có IoU ≥ ngưỡng, không phải mAP toàn khung.

| Phương pháp | Góc median (°) | Góc trung bình (°) | Tịnh tiến median (cm) | Tịnh tiến trung bình (cm) | IoU ≥ 0,5 (%) | IoU ≥ 0,75 (%) |
|---|---:|---:|---:|---:|---:|---:|
| Baseline 16 epoch | 83,79 | 85,68 | 1,64 | 6,31 | 65,37 | 34,28 |
| GeoOnly, SVD không trọng số | 42,54 | 76,85 | 1,47 | 4,29 | 70,49 | 37,81 |
| IsoWeight, giai đoạn A | 40,57 | 76,84 | 1,46 | 4,28 | 71,20 | 36,93 |
| Full, giai đoạn A + Gauss–Newton | 41,13 | 76,65 | 1,47 | 4,28 | 71,20 | 38,69 |

## Bảng 5.2. Phân tầng theo độ sâu Z, Baseline và Aniso Full

| Khoảng Z | n | Góc median Baseline (°) | Góc median Full (°) | Tịnh tiến TB Baseline (cm) | Tịnh tiến TB Full (cm) | IoU ≥ 0,5 Baseline (%) | IoU ≥ 0,5 Full (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Gần, < 0,8 m | 215 | 49,85 | 27,31 | 7,59 | 3,81 | 66,5 | 73,5 |
| Giữa, 0,8–1,3 m | 617 | 76,08 | 32,40 | 6,00 | 3,77 | 68,2 | 75,2 |
| Xa, > 1,3 m | 300 | 105,24 | 84,74 | 6,02 | 5,66 | 58,7 | 61,3 |

## Bảng 5.3. Phân tầng theo mức hiển thị, Baseline và Aniso Full

| Mức hiển thị | n | Góc median Baseline (°) | Góc median Full (°) | Tịnh tiến TB Baseline (cm) | Tịnh tiến TB Full (cm) | IoU ≥ 0,5 Baseline (%) | IoU ≥ 0,5 Full (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Che nặng, < 50% | 402 | 105,47 | 82,04 | 9,66 | 6,53 | 43,8 | 54,0 |
| Che vừa, 50–80% | 439 | 50,28 | 19,00 | 4,47 | 3,26 | 76,3 | 81,3 |
| Thấy rõ, > 80% | 291 | 80,00 | 42,03 | 4,46 | 2,70 | 78,7 | 79,7 |
