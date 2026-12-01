# Báo cáo cuối A/B/C — CIFAR-100

Chốt28/11/2026: test chung chỉ A/B/C. **D** (ViT-B/16 fine-tune, lan_16–18) bổ sung 02/12/2026: có pilot/final, best val 85,38%, **chưa có test D**; không đưa vào bảng test hoặc xếp hạng test.
[HTML23 slide](../visualization/presentation.html), [notebook](../Coursework_Report.ipynb), [protocol](../outputs/final_protocol.json), [report JSON](../outputs/final_report.json).
B/C do các thành viên khác train; local tích hợp, chuẩn hóa và đánh giá chung. Gói nguồn B/C giữ nguyên.

## Kết quả official test

10.000 ảnh/model,100 ảnh/lớp; cùng RTX3050 Laptop, batch16, FP32; không tuning sau test.

| Metric | A | B | C |
|---|---|---|---|
| Accuracy | 81.08% | 89.20% | 80.97% |
| Top-5 | 96.76% | 98.76% | 96.61% |
| Macro precision | 0.8149 | 0.8943 | 0.8141 |
| Macro recall | 0.8108 | 0.8920 | 0.8097 |
| Macro-F1 | 0.8111 | 0.8919 | 0.8099 |
| Weighted-F1 | 0.8111 | 0.8919 | 0.8099 |
| Macro AUC OvR | 0.9967 | 0.9980 | 0.9964 |
| Macro AP OvR | 0.8856 | 0.9429 | 0.8823 |
| Cross-entropy loss | 0.6246 | 0.5046 | 0.6429 |

B hơn A8,12 điểm phần trăm Accuracy; C thấp hơn A0,11 điểm. Không kết luận CNN/ViT luôn thắng.
Precision/recall/F1 macro trên100 lớp; test cân bằng nên macro-F1=weighted-F1 và macro-recall=accuracy.
AUC/AP theo OvR rồi macro; AUC cao không tương đương Top-1 cao trong bài toán100 lớp. Loss thấp hơn tốt hơn.

## Chi phí và nguồn report

| Exp | Thời gian test (s) | Ảnh/s end-to-end | Peak tensor CUDA MiB | Nguồn |
|---|---|---|---|---|
| A | 111.03 | 90.06 | 597.75 | [A](../outputs/runs/lan_14/evaluation/test_best_1/metrics.json) |
| B | 109.72 | 91.14 | 597.75 | [B](../outputs/runs/lan_23/evaluation/test_best_1/metrics.json) |
| C | 114.37 | 87.44 | 465.96 | [C](../outputs/runs/lan_19/evaluation/test_best_2/metrics.json) |

Timing gồm loader/transform/transfer/forward/guard; không phải latency forward-only hoặc benchmark nhiều lượt.
Peak allocated chỉ là tensor CUDA, không phải tổng VRAM driver. Không so train speed trực tiếp giữa máy các thành viên.

## Phân tích và demo

- Đối chiếu30.000 predictions, nhãn/ID chung, probability sums, accuracy/F1/confusion và checksum checkpoint.
- Bảng100 lớp, cặp nhầm lớn, số ảnh sửa/bị thoái lui theo từng cặp A/B/C.
- Demo20 test IDs đầu, cộng3 case theo quy tắc công bố; nhãn và Top-5 thật.
- ViT C chạy lại3 case ×4 biến thể: gốc, che giữa/trái/phải, RGB12880×80 trước normalization.
- Case ID10: sea bị đoán forest ở ảnh gốc; che trái đổi Top-1 sang sea. Không suy ra quan hệ nhân quả từ một mask.
- ID0 mountain giữ Top-1 nhưng score thay đổi; ID5 tulip tiếp tục bị nhầm orchid dù score nhãn thật đổi.
- [9 ảnh biểu đồ/ma trận](../outputs/report_figures/manifest.json):3 confusion100 lớp,3 subset12 lớp khó, metric, chi phí và đường học.
- Ma trận: hàng thật/cột dự đoán; subset bỏ các cột khác nên tổng hàng hiển thị không nhất thiết bằng100.

## Tái lập và sản phẩm

- src/3_evaluate.py là pipeline test chung; protocol cố định best A9/B13/C9 trước test mới.
- src/5_report.py tổng hợp metrics/demo; src/6_plot_report.py xuất PNG không đọc pixel dataset.
- Coursework_Report Run All chỉ đọc artifact; REBUILD_DEMO=False mặc định, không train/test ngầm.
- Ảnh demo và PDF có pixel dataset chỉ ở data/presentation_demo/, được ignore; không đưa lên Git.
- PDF local: data/presentation_demo/ViT_Final_Report.pdf; HTML mở trực tiếp được, có snapshot thật.

## Giới hạn và kiểm chứng

- D thiếu do thời gian; không đối chiếu CNN/ViT khi cả hai cùng full fine-tune.
- Một seed,12 nhóm duplicate xuyên split giữ nguyên và công bố.
- C có test nguồn cũ trước thời điểm khóa nhóm chưa xác nhận; test mới không xóa giới hạn này.
- B lần đầu dừng guard commit3055,21 MiB; thoát tiến trình, bộ nhớ hồi phục, chạy lại cùng protocol thành công; không hạ guard.
- Attention lý thuyết là minh họa; chưa có heatmap attention thật, không gán demo mask thành attention.
- Edge headless:23 slide, metric/ảnh/PNG, filter100 lớp, điều hướng, mobile/desktop, file/HTTP và in đạt; không lỗi JS.

- Bổ sung10 ảnh mới với demo, test IDs20–29; nút “10 ảnh mới” mở trực tiếp, xem Top-5 A/B/C. Các ảnh đã nằm trong test10.000 ảnh; không gọi là chưa từng đánh giá.
