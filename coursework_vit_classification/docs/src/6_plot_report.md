# 6_plot_report.py — Ảnh biểu đồ và ma trận

Source: [6_plot_report.py](../../src/6_plot_report.py).

| 5W1H | Mô tả |
|---|---|
| What | Xuất9 PNG có nhãn/trục từ metric và history thực |
| Why | Dùng trực tiếp trong HTML, PDF và slide, mở ảnh độ phân giải cao |
| Which | Matplotlib Agg, NumPy, final_report.json và history A/B/C |
| When | Sau5_report.py, không cần inference hoặc ảnh dataset |
| Where | outputs/report_figures/ và manifest.json |
| How | Heatmap100 lớp/subset12 lớp khó, bar metric/cost và đường học |

```powershell
.venv/Scripts/python.exe coursework_vit_classification/src/6_plot_report.py
```

- confusion_A/B/C.png: đủ100 lớp, hàng thật/cột dự đoán, scale số ảnh0–100 thống nhất.
- confusion_hard_A/B/C.png:12 lớp recall thấp nhất của từng model; có số lượng trong từng ô.
- Subset chỉ giữ một phần cột; tổng hàng hiển thị không nhất thiết bằng100, không được diễn giải thành toàn confusion.
- metric_comparison.png: Accuracy,Top-5,macro-F1/AP/AUC và loss; trục phần trăm0–100, loss thấp hơn tốt hơn.
- evaluation_cost.png: thời gian end-to-end và CUDA tensor peak, không phải forward-only latency/tổng VRAM driver.
- learning_curves.png: train/validation của3 final, không trộn đường test vào epoch.
- Hình chỉ chứa số liệu, không pixel dataset; có thể đưa các PNG này vào Git.
- Ảnh demo/PDF chứa pixel dataset lưu riêng trong data/ ignore.
