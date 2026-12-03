# Ghi nhận hỗ trợ AI — báo cáo cuối

Lịch sử: [AI_usage_before_final_2026-11-28.md](AI_usage_before_final_2026-11-28.md).

## 28/11/2026 — Chốt3 exp, đánh giá và báo cáo

- Khóa A/B/C theo yêu cầu; B/C giữ provenance thành viên khác train.
- 02/12/2026: AI cập nhật runs README, progress và docs trạng thái cho D (lan_16–18, chỉ validation); ghi xung đột tên lan_16–18 giữa C và D; sinh lại presentation.html và 2 notebook với D ở mức validation.
- 02/12/2026: AI soạn mục "Đánh giá chốt" theo 3 ý của người dùng, tính số liệu từ history/config và thêm vào Final_Report, HTML, notebook.
- Chạy3_evaluate.py trên GPU cho10.000 ảnh/model; B dừng guard lần đầu rồi chạy lại đạt cùng cấu hình.
- Tạo5_report.py để kiểm tra chéo predictions, tổng hợp metric/lỗi và chạy demo ViT3 case ×4 biến thể.
- Tạo6_plot_report.py:9 PNG từ số liệu thực, không dùng pixel dataset trong biểu đồ Git.
- Dựng lại HTML23 slide, mặc định deck, thêm ảnh ma trận/biểu đồ, bảng test,Top-5 và phân tích occlusion thực.
- Hoàn thiện notebook đọc artifact; mặc định không train/test/rebuild demo.
- Edge desktop/mobile/file/HTTP/print đạt; kiểm tra PNG,ảnh,metric,filter,keyboard và lỗi JS.
- Lưu PDF/ảnh dataset trong data/ ignore; cập nhật docs/progress. Chưa commit/push phần mới.

## 28/11/2026 — Bộ demo mới

- Làm rõ CIFAR-100, chọn10 IDs20–29 ngoài demo trước; tái dùng predictions thật, không gán là unseen test.
- Bổ sung gallery/chọn bộ/nút mở nhanh, cập nhật manifest/report và5_report.py để tái sinh; Edge kiểm chứng nhãn/Top-5/ảnh/responsive/PDF đạt.

## 03/12/2026 — Xuất bản dữ liệu qua Git LFS

- Theo yêu cầu người dùng, xuất bản 11 file CIFAR-100/RGB/pretrained ViT (870 MB) qua Git LFS trên `cousework`, commit `a57070b`.
- README hướng dẫn clone nhánh ở chế độ skip-smudge, chỉ `git lfs pull --include="coursework_vit_classification/data/**"` và cài requirements; tránh tải tất cả checkpoint lớn.
- README data-only pull đã push thêm tại `5992501` để bạn chạy workflow mà không cần tải các checkpoint thí nghiệm.
- Xác minh remote trỏ `a57070b`; không còn object LFS chờ push.
