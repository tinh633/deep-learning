# 5_report.py — Tổng hợp báo cáo và demo

Source: [5_report.py](../../src/5_report.py).

| 5W1H | Mô tả |
|---|---|
| What | Tổng hợp test A/B/C, lỗi theo lớp/cùng ID và demo che vùng ViT |
| Why | Trình bày từ artifact thật, có provenance và kiểm tra chéo |
| Which | final_protocol,3 report test mới, predictions10.000 ảnh/model, C best và CIFAR100 |
| When | Sau khi3_evaluate.py hoàn tất cả ba model theo protocol chốt |
| Where | outputs/final_report.json; ảnh chỉ trong data/presentation_demo/ |
| How | Tái tính metric/count, giữ source paths, chọn case theo quy tắc, inference C FP32 |

```powershell
.venv/Scripts/python.exe -u coursework_vit_classification/src/5_report.py
```

- Không train, không chọn checkpoint hoặc tuning theo test.
- Từ chối report có mtime trước thời điểm khóa, sai checkpoint SHA/epoch, thiếu10.000 ảnh hoặc sai class order.
- Đối chiếu accuracy/F1, probability sum, confusion support100/lớp và nhãn cùng ID giữa ba model.
- Thống kê ảnh được sửa/bị thoái lui giữa từng cặp, không chỉ nhìn accuracy tổng.
- Demo gồm20 ID test đầu tiên và3 case đầu tiên khớp quy tắc lỗi đã công bố.
- Lưu Top-5 thật, nhãn, ID, ảnh gốc; không nhúng pixel vào JSON/HTML để commit.
- C chạy thêm ảnh gốc/che giữa/trái/phải: RGB128,80×80 trên ảnh224, tọa độ half-open.
- Đối chiếu score ảnh gốc với predictions C để kiểm tra preprocessing/tính nhất quán.
- Ảnh trong data/ được ignore; khi clone cần dataset/checkpoint local và chạy script để tái sinh.
- HTML đọc snapshot final_report; notebook Run All chỉ đọc artifact, tùy chọn rebuild demo mặc định tắt.
- Source C có test cũ trước khi nhóm khóa chưa xác nhận; báo cáo công bố giới hạn, không coi test mới xóa giới hạn này.
- final_report.json vẫn chỉ A/B/C (protocol khóa); metric test D (84,96%) lấy từ D_ban_giao/.../test_best_1 và gắn riêng trong HTML/notebook.

- Bổ sung10 ảnh mới với demo, test IDs20–29; nút “10 ảnh mới” mở trực tiếp, xem Top-5 A/B/C. Các ảnh đã nằm trong test10.000 ảnh; không gọi là chưa từng đánh giá.
