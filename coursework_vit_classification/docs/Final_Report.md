# Báo cáo cuối A/B/C/D — CIFAR-100

Chốt28/11/2026: test chung A/B/C theo protocol đã khóa. **D** (ViT-B/16 fine-tune, lan_16–18) bổ sung 02/12/2026: best val 85,38% và **đã test 1 lần** (best.pt, epoch 7): 84,96%. D chạy test **sau khi khóa protocol, trên CPU FP32**, nên ghi riêng là kết quả bổ sung, không nằm trong `final_protocol.json`.
[HTML24 slide](../visualization/presentation.html), [notebook](../Coursework_Report.ipynb), [protocol](../outputs/final_protocol.json), [report JSON](../outputs/final_report.json).
B/C do các thành viên khác train; local tích hợp, chuẩn hóa và đánh giá chung. Gói nguồn B/C giữ nguyên.

## Kết quả official test

10.000 ảnh/model,100 ảnh/lớp; batch16, FP32; không tuning sau test. A/B/C cùng RTX3050 Laptop theo protocol khóa; D chạy trên CPU sau khóa (checkpoint best.pt epoch 7, SHA-256 1a823f04…).

| Metric | A | B | C | D (sau khóa, CPU) |
|---|---|---|---|---|
| Accuracy | 81.08% | 89.20% | 80.97% | 84.96% |
| Top-5 | 96.76% | 98.76% | 96.61% | 97.87% |
| Macro precision | 0.8149 | 0.8943 | 0.8141 | 0.8580 |
| Macro recall | 0.8108 | 0.8920 | 0.8097 | 0.8496 |
| Macro-F1 | 0.8111 | 0.8919 | 0.8099 | 0.8498 |
| Weighted-F1 | 0.8111 | 0.8919 | 0.8099 | 0.8498 |
| Macro AUC OvR | 0.9967 | 0.9980 | 0.9964 | 0.9967 |
| Macro AP OvR | 0.8856 | 0.9429 | 0.8823 | 0.9177 |
| Cross-entropy loss | 0.6246 | 0.5046 | 0.6429 | 0.6008 |

B hơn A8,12 điểm phần trăm Accuracy; C thấp hơn A0,11 điểm. D hơn C 3,99 điểm nhưng thấp hơn B 4,24 điểm. Không kết luận CNN/ViT luôn thắng.
Precision/recall/F1 macro trên100 lớp; test cân bằng nên macro-F1=weighted-F1 và macro-recall=accuracy.
AUC/AP theo OvR rồi macro; AUC cao không tương đương Top-1 cao trong bài toán100 lớp. Loss thấp hơn tốt hơn.

## Chi phí và nguồn report

| Exp | Thời gian test (s) | Ảnh/s end-to-end | Peak tensor CUDA MiB | Nguồn |
|---|---|---|---|---|
| A | 111.03 | 90.06 | 597.75 | [A](../outputs/runs/lan_14/evaluation/test_best_1/metrics.json) |
| B | 109.72 | 91.14 | 597.75 | [B](../outputs/runs/lan_23/evaluation/test_best_1/metrics.json) |
| C | 114.37 | 87.44 | 465.96 | [C](../outputs/runs/lan_19/evaluation/test_best_2/metrics.json) |
| D | 453.72 (CPU) | 22.04 | n/a (CPU) | [D](../D_ban_giao/training/lan_18/evaluation/test_best_1/metrics.json) |

D chạy trên CPU nên thời gian không so sánh được với A/B/C (GPU).
Timing gồm loader/transform/transfer/forward/guard; không phải latency forward-only hoặc benchmark nhiều lượt.
Peak allocated chỉ là tensor CUDA, không phải tổng VRAM driver. Không so train speed trực tiếp giữa máy các thành viên.

## Phân tích và demo

- Đối chiếu30.000 predictions, nhãn/ID chung, probability sums, accuracy/F1/confusion và checksum checkpoint.
- Bảng100 lớp, cặp nhầm lớn, số ảnh sửa/bị thoái lui theo từng cặp A/B/C.
- D so với A/B/C trên cùng 10.000 ID: A→D sửa 985, thoái lui 597; C→D sửa 957, thoái lui 558; B→D sửa 402 (cả hai sai 678, cả hai đúng 8.094), D thoái lui 826 so với B.
- D: 8 lớp F1<0,7, 6 lớp F1≥0,95; thấp nhất girl 0,55, boy 0,66, bowl 0,68. Cặp nhầm nhiều nhất: girl→woman 34, snake→worm 21, shark→dolphin 17, maple→oak 16, oak→willow 16.
- Demo20 test IDs đầu, cộng3 case theo quy tắc công bố; nhãn và Top-5 thật.
- ViT C chạy lại3 case ×4 biến thể: gốc, che giữa/trái/phải, RGB12880×80 trước normalization.
- Case ID10: sea bị đoán forest ở ảnh gốc; che trái đổi Top-1 sang sea. Không suy ra quan hệ nhân quả từ một mask.
- ID0 mountain giữ Top-1 nhưng score thay đổi; ID5 tulip tiếp tục bị nhầm orchid dù score nhãn thật đổi.
- [11 ảnh biểu đồ/ma trận](../outputs/report_figures/manifest.json): 4 confusion100 lớp, 4 subset12 lớp khó, metric, chi phí và đường học, gồm D (sau khóa).
- Ma trận: hàng thật/cột dự đoán; subset bỏ các cột khác nên tổng hàng hiển thị không nhất thiết bằng100.

## Tái lập và sản phẩm

- src/3_evaluate.py là pipeline test chung; protocol cố định best A9/B13/C9 trước test mới.
- src/5_report.py tổng hợp metrics/demo (A/B/C khóa); src/6_plot_report.py xuất PNG, thêm D từ D_ban_giao (không đọc pixel dataset).
- Coursework_Report Run All chỉ đọc artifact; REBUILD_DEMO=False mặc định, không train/test ngầm.
- Ảnh demo và PDF có pixel dataset chỉ ở data/presentation_demo/, được ignore; không đưa lên Git.
- PDF local: data/presentation_demo/ViT_Final_Report.pdf; HTML mở trực tiếp được, có snapshot thật.

## Đánh giá chốt

D (lan_16–18): validation cho cả A–D; test có A/B/C theo protocol khóa và D bổ sung sau khóa (CPU).

### 1. Dữ liệu ít so với model: overfit là hiển nhiên, nhưng model vẫn học được

- 45.000 ảnh train (450 ảnh/lớp) so với 85,9–87,7 triệu tham số: ≈1.900 tham số cho mỗi ảnh.
- Fine-tune gần thuộc lòng tập train: train cuối run 99,19% (B), 98,82% (D) so với val 88,98% / 85,36%; train loss 0,03–0,04.
- Val loss thấp nhất ở epoch 3 rồi tăng: B 0,352 → 0,537; D 0,530 → 0,700. Accuracy val đỉnh muộn hơn (epoch 13 và 7): model ngày càng tự tin quá mức.
- Overfit không chỉ do số tham số: A/C chỉ học head (102.500 / 76.900 tham số) vẫn lệch train–val 11,8 / 14,3 điểm. 45.000 ảnh là ít ngay cả cho head; weight decay 0 và chỉ lật ngang nên ít chính quy hóa.
- Vẫn học được: val 81–90% trên 100 lớp (ngẫu nhiên 1%); test A 81,08%, B 89,20%, C 80,97%, D 84,96%. Phần lớn nhờ weights pretrained ImageNet, không phải học từ đầu trên 45.000 ảnh.
- Dùng best checkpoint (epoch 7–13), không dùng epoch 20. Val loss và accuracy chọn epoch khác nhau (3 so với 7/13); protocol chọn theo accuracy, tie-break loss, chưa so sánh tiêu chí loss trên test vì không tuning theo test.
- Test thấp hơn val 0,4–1,1 điểm (A 81,46→81,08; B 89,70→89,20; C 82,08→80,97; D 85,38→84,96): chọn theo validation không lạc quan quá mức.

### 2. Thời gian train lâu

| Exp | Final 20 epoch | Cả pilot + final | Máy | s/epoch |
|---|---|---|---|---|
| A | 1,87 h | 2,81 h | RTX 3050 Laptop | 336 |
| B | 5,59 h | 9,09 h | RTX 3050 Laptop | 1.006 |
| C | 1,77 h | 2,69 h | Tesla T4 | 318 |
| D | 14,74 h | 28,97 h | Apple MPS (pilot lan_16 chạy CPU 10,53 h) | 2.653 |

- Fine-tune tốn ≈3× (ConvNeXt) đến ≈8× (ViT) freeze, nhưng khác GPU và D không dùng AMP: không dùng làm benchmark.
- B hơn A +8,24 điểm val cho ≈3× thời gian; D hơn C +3,30 điểm val (+3,99 test) cho ≈8× (khác máy).
- Best epoch 7–13/20 nên 35% (B) đến 65% (D) thời gian sau best không cải thiện val. Early stopping có thể cắt nhiều giờ; chưa thử để giữ protocol.
- Pilot LR 1e-4 của D chạy CPU 10,53 h nhưng không được chọn. Ngân sách giờ train là lý do chỉ có 1 seed và 2 LR mỗi pilot.

### 3. Chọn model phù hợp dữ liệu

- Dữ liệu ít: ưu tiên pretrained và LR nhỏ. LR 3e-5 hơn 1e-4 (B 89,42% so với 87,84%; D 85,06% so với 79,58%); fine-tune hơn freeze.
- Freeze: ConvNeXt ≈ ViT (test 81,08% / 80,97%). Fine-tune: ConvNeXt hơn ViT 4,32 điểm val (89,70% so với 85,38%) và 4,24 điểm test (89,20% so với 84,96%).
- Giải thích khả dĩ, chưa kiểm chứng: ViT ít thiên kiến cục bộ nên cần nhiều dữ liệu hơn; chỉ 1 seed.
- Tiêu chí chọn: tỉ lệ dữ liệu/tham số; pretrained gần miền dữ liệu; ngân sách giờ GPU và VRAM; chọn bằng validation, không bằng test; báo cả chi phí cùng accuracy.
- Với dữ liệu này: B chính xác nhất (test 89,20%); A/C rẻ nhất (≈2 giờ, ≈81%); D tốn nhất nhưng test vẫn thấp hơn B 4,24 điểm.
- Chưa thử: model nhỏ hơn (ConvNeXt-Tiny, ViT-S), mở một phần block cuối, augmentation mạnh hơn, weight decay > 0, scheduler, nhiều seed.

### 4. Chốt tổng

- Tốt nhất: B (test 89,20%, F1 0,8919). A ≈ C (81,08% / 80,97%). D test 84,96% (val 85,38%), xếp sau B, trên A/C.
- Không kết luận tổng quát: 1 seed, 12 nhóm trùng, khác máy, D ngoài protocol đã khóa.

## Giới hạn và kiểm chứng

- D test chạy sau khi khóa protocol, trên CPU, 1 lần duy nhất; không dùng để chọn lại model/LR. Timing D không so sánh được với A/B/C.
- Một seed,12 nhóm duplicate xuyên split giữ nguyên và công bố.
- C có test nguồn cũ trước thời điểm khóa nhóm chưa xác nhận; test mới không xóa giới hạn này.
- B lần đầu dừng guard commit3055,21 MiB; thoát tiến trình, bộ nhớ hồi phục, chạy lại cùng protocol thành công; không hạ guard.
- Attention lý thuyết là minh họa; chưa có heatmap attention thật, không gán demo mask thành attention.
- Edge headless 28/11:23 slide, metric/ảnh/PNG, filter100 lớp, điều hướng, mobile/desktop, file/HTTP và in đạt; không lỗi JS.

- Bổ sung10 ảnh mới với demo, test IDs20–29; nút “10 ảnh mới” mở trực tiếp, xem Top-5 A/B/C. Các ảnh đã nằm trong test10.000 ảnh; không gọi là chưa từng đánh giá.
