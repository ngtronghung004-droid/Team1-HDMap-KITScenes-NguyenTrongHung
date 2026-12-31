# Team 1 – HDMap Generation (Phase 1): KITScenes BMap Viewer & HDMap Survey

- **Thành viên:** Nguyễn Trọng Hùng
- **Nhóm:** Team 1 – HDMap Generation (*E2E Data Foundation & Scenario Intelligence*)
- **Giai đoạn:** Phase 1 – Research & Technical Exploration (Tuần 1–2)

---

## 1. Minh chứng thực nghiệm: KITScenes BMap Viewer (2D / 3D HD Map + LiDAR + Camera)

Ứng dụng Web Viewer chạy local (`http://127.0.0.1:8095/`) đọc trực tiếp dữ liệu gốc từ **KITScenes** (read-only, không chỉnh sửa dữ liệu nguồn) để trực quan hóa đồng thời:
- **Bản đồ HD Map (Lanelet2 `.osm`):** 529 lanelets, 1.400 ways, 4.231 nodes (cao độ `ele`: `[144.266, 155.411] m`, tự động lọc sentinel `-FLT_MAX` ở 113 node thiếu cao độ), phân biệt dữ liệu gốc (*Source*) và đường tâm suy dẫn (*Derived Centerline*), hiển thị biển báo StVO.
- **Cảm biến LiDAR 3D & Accumulated Base Map:** 220 frames, ~39.529 điểm LiDAR/frame, tích lũy bản đồ nền 3D (`.bmap` / point cloud).
- **Hệ thống 7 Camera đồng bộ & chiếu bản đồ lên ảnh (`proj=1`):** `camera_base_front_center`, `camera_ring_front`, `camera_ring_front_left`, `camera_ring_front_right`, `camera_ring_rear`, `camera_ring_rear_left`, `camera_ring_rear_right`.
- **Scene thử nghiệm:** `c34c778f-ad8c-0aa9-7e1a-c86a73f887c7`.

### Kết quả trực quan hóa BMap & Topology
![KITScenes Styled BMap](assets/bmap_styled_kitscenes.png)
![Polygon vs Topology](assets/polygon_vs_topology.png)

### Cách cài đặt và chạy local (`http://127.0.0.1:8095/`)

```bash
# 1. Cài đặt thư viện
pip install -r requirements.txt

# 2. Chạy KITScenes BMap Viewer (tự động nạp scene trong thư mục kitscenes_raw/ của repo)
python bmap_viewer/server.py
```

Sau khi chạy, mở trình duyệt tại **`http://127.0.0.1:8095/`**.

> **Ghi chú dữ liệu (`kitscenes_raw/`):** Repository đã đóng gói sẵn đầy đủ scene `c34c778f-ad8c-0aa9-7e1a-c86a73f887c7` (~297 MB gồm 100% HD Map Lanelet2, 220 frame LiDAR và đủ 7 camera tối ưu ở chiều rộng 960px giữ nguyên tỷ lệ hiệu chuẩn `calib.json`) để người chấm/thành viên nhóm clone về là chạy xem trực tiếp được ngay.

---

## 2. Cấu trúc thư mục

```text
Team1-HDMap-KITScenes-NguyenTrongHung/
├── README.md
├── requirements.txt                                        # Thư viện Python cho BMap Viewer & scripts
├── .gitignore
├── bmap_viewer/                                            # Ứng dụng KITScenes BMap Viewer (2D/3D + LiDAR + Camera)
│   ├── server.py                                           # HTTP API Server (cổng 8095)
│   ├── data_loader.py                                      # Đọc & chuẩn hóa map.osm, LiDAR, Camera, Calibration
│   ├── static/index.html                                   # Giao diện Web Viewer 2D/3D tương tác
│   └── autoware_ui.html                                    # Giao diện thử nghiệm theo phong cách Autoware
├── scripts/                                                # Các script xử lý, dựng BMap & kiểm tra dữ liệu
│   ├── build_bmap.py                                       # Dựng bản đồ nền BMap từ dữ liệu KITScenes
│   ├── render_styled_bmap.py                               # Render ảnh BMap có styling
│   ├── autoware_demo.py                                    # Demo cấu trúc bản đồ kiểu Autoware
│   ├── demo_full.py / demo_local.py / demo_kitti360_style.py
│   ├── inspect_lanelet2_osm.py                             # Phân tích & vẽ bản đồ vector Lanelet2 (.osm)
│   └── inspect_pcd_bev.py                                  # Phân tích & chiếu BEV bản đồ Point Cloud (.pcd)
├── sample_data/
│   └── map_sample.osm                                      # File bản đồ Lanelet2 mẫu để chạy thử script
├── docs/                                                   # 3 tài liệu PDF chuyên đề (Evidence Tuần 2)
│   ├── 01-KITScenes-va-Bieu-dien-HDMap.pdf
│   ├── 02-So-sanh-Lanelet2-va-OpenDRIVE.pdf
│   └── 03-Survey-MapTR-MapTracker-va-Production-HDMap.pdf
└── assets/                                                 # Ảnh kết quả BMap & 7 sơ đồ kiến trúc kỹ thuật
    ├── bmap_styled_kitscenes.png
    ├── polygon_vs_topology.png
    └── 01..07_*.jpg
```

---

## 3. Tài liệu PDF chuyên đề (`docs/`)

| STT | File tài liệu | Nội dung chính |
| :---: | :--- | :--- |
| 01 | [01-KITScenes-va-Bieu-dien-HDMap.pdf](docs/01-KITScenes-va-Bieu-dien-HDMap.pdf) | Nhật ký tiến độ Tuần 2, kiến trúc đa cảm biến KITScenes & so sánh Point Cloud vs. Vector Map |
| 02 | [02-So-sanh-Lanelet2-va-OpenDRIVE.pdf](docs/02-So-sanh-Lanelet2-va-OpenDRIVE.pdf) | Cấu trúc Lanelet2, OpenDRIVE, bảng so sánh chi tiết & đề xuất chuẩn đầu ra cho Team 1 |
| 03 | [03-Survey-MapTR-MapTracker-va-Production-HDMap.pdf](docs/03-Survey-MapTR-MapTracker-va-Production-HDMap.pdf) | Khảo sát MapTR/MapTRv2/MapTracker & 4 hệ thống công nghiệp kèm 7 sơ đồ minh họa |

---

## 4. Sơ đồ minh họa khảo sát (`assets/`)

### Nhánh Học thuật (MapTR → MapTRv2 → MapTracker)
![MapTR Architecture](assets/01_maptr_architecture.jpg)
![MapTracker Architecture](assets/03_maptracker_architecture.jpg)

### Nhánh Công nghiệp (Baidu Apollo, Mobileye REM, Aurora Atlas, TomTom)
![Baidu Apollo Offline HDMap Pipeline](assets/04_baidu_apollo_pipeline.jpg)
![Mobileye REM Crowdsourced Mapping](assets/05_mobileye_rem_pipeline.jpg)

---

## 5. Định hướng Phase 2 (Tuần 3–4)

- Kế thừa chuẩn **Lanelet2 (`.osm`)** kết hợp đồ thị làn đường (`lane_graph`) trên bộ dữ liệu **KITTI-360** cùng Team 1.
- Triển khai mở rộng tính năng **Lane-level Routing (A\*)** (chọn Điểm đầu → Điểm cuối → nút *Bắt đầu*) tuân thủ chiều đi, giới hạn tốc độ và trực quan hóa trên Web Viewer.
