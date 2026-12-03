# Tiến độ coursework — chốt báo cáo

Lịch sử: [progress_before_final_2026-11-28.md](progress_before_final_2026-11-28.md).

## 28/11/2026 — Phạm vi được chốt

- Chốt3 thí nghiệm A/B/C, giữ best checkpoints A9/B13/C9; D không hoàn thành do giới hạn thời gian.
- B/C do thành viên khác train; gói bàn giao nguồn giữ nguyên. Local đánh giá/test và dựng báo cáo.
- final_protocol.json khóa trước test chung; config mặc định vẫn RUN_TEST=False và TRAINING_APPROVED=False.

## Kết quả và artifact

- Test đủ10.000 ảnh/model: A81,08%/F1.8111; B89,20%/F1.8919; C80,97%/F1.8099.
- Report A lan_14/test_best_1, B lan_23/test_best_1, C lan_19/test_best_2. Không dùng report C nguồn cũ thay lượt mới.
- B lần đầu dừng memory guard, chạy lại cùng protocol đạt; final_evaluation_notes.json giữ nguyên nguyên nhân/giới hạn.
- 5_report.py xác minh30.000 predictions và xuất final_report.json,20 ảnh demo/Top-5 cùng3 case che vùng inference thật.
- 6_plot_report.py xuất9 PNG: confusion100 lớp/subset12 lớp cho A/B/C, metric, chi phí và đường học.
- presentation.html23 slide, mặc định trình chiếu; có metric test/validation riêng, ảnh ma trận, biểu đồ và lỗi theo cùng ID.
- Coursework_Report.ipynb đã có nội dung, Run All đọc artifact; tùy chọn rebuild demo tắt mặc định.
- Pixel demo và PDF local chỉ trong data/presentation_demo/, không đưa vào Git.
- [Báo cáo cuối](Final_Report.md) lưu bảng metric, provenance, nguồn và cách tái lập.

## Kiểm chứng và giới hạn

- Edge desktop1600/mobile390,23 slide, biểu đồ/PNG/filter/Top-5/12 ảnh occlusion, điều hướng, file/HTTP và in đạt; không JS error.
- Không hạ memory guard, không train/tuning theo test. Thiếu D,1 seed,12 nhóm trùng và test C nguồn cũ được công bố.
- Last published: 5992501 (data-only LFS pull guidance); dataset commit: a57070b.


## 02/12/2026 — Bổ sung Exp D (ViT-B/16 fine-tune toàn bộ)

- Đã có D tại lan_16–18 (commit "Add ViT training results lan_16 lan_17 lan_18"); `_mac` là bản sao giống hệt.
- Pilot LR 5 epoch: 1e-4 → 79,58% (lan_16, CPU); 3e-5 → 85,06% (lan_17, MPS). Chọn 3e-5.
- Final lan_18: 20/20 epoch, LR 3e-5, best val 85,38% (epoch 7), seed 42, batch 16.
- Validation: B 89,70% > D 85,38% > C 82,08% > A 81,46%. Test D (sau khóa, CPU): 84,96%, F1 0,8498; chưa vào final_protocol.json.
- Xung đột: local lan_16/17/18 trước là smoke/pilot C; manifest C không còn khớp, bản gốc ở C_ban_giao/.
- Đã cập nhật docs mô tả D và sinh lại presentation.html (snapshot có D lan_18, thanh/đường học validation), Coursework_Report.ipynb (mục D validation), Training_Monitor.ipynb (chạy lại, ẩn bản sao `_mac`).
- Kiểm tra: Chrome headless thấy D 85,38%, đường học lan_18 best epoch 7; hai notebook chạy hết, không lỗi. Chưa sửa final_report/final_validation.json (khóa theo protocol A/B/C).
- Cần quyết định: đánh giá test D ngoài protocol đã khóa hay chỉ báo cáo D ở mức validation; đổi tên D để hết trùng C.

## 02/12/2026 — Đánh giá chốt

- Thêm mục "Đánh giá chốt" vào Final_Report, slide mới trong presentation.html (24 slide) và notebook báo cáo.
- Chốt 3 ý: dữ liệu ít so với model nên overfit hiển nhiên nhưng vẫn học được; thời gian train lâu; cách chọn model theo dữ liệu.
- Số liệu lấy từ history/config: gap train–val, val loss, giờ train, tham số; D vẫn chỉ validation.

## 28/11/2026 — Thêm10 ảnh demo mới

- ID20–29, chưa xuất hiện trong demo cũ ID0–19; lấy nhãn/Top-5 từ test artifacts hiện có, không chạy test/tuning lại.
- HTML có10 thumbnail,nút mở nhanh và chọn bộ cũ/mới; ảnh local trong data/ ignore, manifest ở outputs/fresh_demo_manifest.json.
- Edge đạt10 ảnh/nhãn/Top-5 A/B/C, chuyển bộ,desktop/mobile,file mode và PDF; không lỗi JS.

## 02/12/2026 — Test D
- Test best.pt lan_18 (epoch 7) trên 10.000 ảnh, CPU FP32, 453,72 s: acc 84,96%, Top-5 97,87%, macro-F1 0,8498, AUC 0,9967, AP 0,9177, loss 0,6008.
- Xếp hạng test: B 89,20% > D 84,96% > A 81,08% ≈ C 80,97%. Test D chạy sau khóa protocol, không dùng để chọn lại gì.
- Đã cập nhật Final_Report, Experiment_Results, README, runs README. Presentation/notebook cập nhật riêng.

## 03/12/2026 — Xuất bản dữ liệu qua Git LFS

- Đưa CIFAR-100 archive, bản giải nén, RGB chunks và pretrained ViT cache lên nhánh `cousework`; 11 file, 870 MB, commit `a57070b`.
- `.gitattributes` theo dõi `coursework_vit_classification/data/**` bằng LFS; xác nhận upload 11/11 và remote ref `a57070b`.
- README hướng dẫn clone skip-smudge, tải data chọn lọc và cài requirements; hướng dẫn tải chọn lọc cập nhật tại `5992501`.
