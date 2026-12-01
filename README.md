# Coursework — ViT image classification trên CIFAR-100

Nhánh cousework dành cho đồ án phân loại CIFAR-100 bằng ViT, đối chiếu CNN baseline.
Các lab và benchmark được giữ ở nhánh riêng; bản local không bị xóa.

- [Hướng dẫn dự án](coursework_vit_classification/README.md)
- [Phân tích yêu cầu](coursework_vit_classification/docs/define/Requirements_Analysis.md)
- [Kế hoạch triển khai](coursework_vit_classification/docs/design/Implementation_Plan.md)
- [Tiến độ thực tế](coursework_vit_classification/docs/progress.md)
- [HTML explorer](coursework_vit_classification/visualization/explorer.html)

A/B/C đã hoàn tất pilot/final; D (lan_16–18) đã có pilot/final, best val 85,38%, chưa test. [Chỉ mục runs](coursework_vit_classification/outputs/runs/README.md).
B/C do các thành viên khác train; local tích hợp bản sao tên run thống nhất, giữ nguyên B_ban_giao/ và C_ban_giao/.
Giảng viên đã xác nhận phạm vi ViT classification trên CIFAR-100.
Dataset, pixel ảnh và cache không commit; checkpoint chia sẻ bằng Git LFS theo manifest.
[HTML trình bày ViT](coursework_vit_classification/visualization/presentation.html) đã có khung theo PDF; demo thực còn bổ sung.
AGENTS.md và docs_for_agent/ giữ quy tắc làm việc chung cho workspace.
