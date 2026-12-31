# Team 1 – HDMap Generation (Phase 1): KITScenes & HDMap Survey

- **Thành viên:** Nguyễn Trọng Hùng
- **Nhóm:** Team 1 – HDMap Generation (*E2E Data Foundation & Scenario Intelligence*)
- **Giai đoạn:** Phase 1 – Research & Technical Exploration (Tuần 1–2)

---

## 1. Tổng quan nội dung

Repository này lưu trữ toàn bộ kết quả nghiên cứu, tài liệu chuyên đề, sơ đồ minh họa và script khám phá dữ liệu cho Phase 1:

1. **Cấu trúc dữ liệu KITScenes & Bản đồ đa phương thức:** Phân tích đa cảm biến (Camera, LiDAR, Radar, GNSS/INS), đồng bộ timestamp, calibration và so sánh **Point Cloud Map (`.pcd`) vs. Vector Map (`.osm`)**.
2. **Chuẩn bản đồ HD Map:** Phân tích cấu trúc **Lanelet2** (Node–Way–Relation, Topology, Regulatory Elements) và đối chiếu với **ASAM OpenDRIVE** (Reference Line, Road, Junction).
3. **Nhánh Học thuật (Online Vectorized HD Map):** Khảo sát mạch tiến hóa **MapTR → MapTRv2 → MapTracker**.
4. **Nhánh Công nghiệp (Production HDMap Pipelines):** Khảo sát quy trình xây dựng & cập nhật bản đồ của **Baidu Apollo**, **Aurora Atlas**, **TomTom** và **Mobileye REM**.

---

## 2. Cấu trúc thư mục

```text
Team1-HDMap-KITScenes-NguyenTrongHung/
├── README.md
├── .gitignore
├── docs/                                                   # 3 tài liệu PDF chuyên đề (Evidence Tuần 2)
│   ├── 01-KITScenes-va-Bieu-dien-HDMap.pdf
│   ├── 02-So-sanh-Lanelet2-va-OpenDRIVE.pdf
│   └── 03-Survey-MapTR-MapTracker-va-Production-HDMap.pdf
├── assets/                                                 # 7 sơ đồ minh họa kỹ thuật
│   ├── 01_maptr_architecture.jpg
│   ├── 02_maptrv2_architecture.jpg
│   ├── 03_maptracker_architecture.jpg
│   ├── 04_baidu_apollo_pipeline.jpg
│   ├── 05_mobileye_rem_pipeline.jpg
│   ├── 06_aurora_atlas_pipeline.jpg
│   └── 07_tomtom_hybrid_pipeline.jpg
└── scripts/                                                # Code Python chạy local khám phá dữ liệu
    ├── inspect_lanelet2_osm.py                             # Phân tích & vẽ bản đồ vector Lanelet2 (.osm)
    └── inspect_pcd_bev.py                                  # Phân tích & chiếu BEV bản đồ Point Cloud (.pcd)
```

### Chạy nhanh script local (`scripts/`)

```bash
pip install matplotlib numpy open3d
python scripts/inspect_lanelet2_osm.py --osm path/to/map.osm --out lanelet2_preview.png
python scripts/inspect_pcd_bev.py --pcd path/to/pointcloud_map.pcd --voxel 0.25 --out pcd_bev.png
```

---

## 3. Tài liệu PDF chuyên đề (`docs/`)

| STT | File tài liệu | Nội dung chính |
| :---: | :--- | :--- |
| 01 | [01-KITScenes-va-Bieu-dien-HDMap.pdf](docs/01-KITScenes-va-Bieu-dien-HDMap.pdf) | Nhật ký tiến độ Tuần 2, kiến trúc đa cảm biến KITScenes & so sánh Point Cloud vs. Vector Map |
| 02 | [02-So-sanh-Lanelet2-va-OpenDRIVE.pdf](docs/02-So-sanh-Lanelet2-va-OpenDRIVE.pdf) | Cấu trúc Lanelet2, OpenDRIVE, bảng so sánh chi tiết & đề xuất chuẩn đầu ra cho Team 1 |
| 03 | [03-Survey-MapTR-MapTracker-va-Production-HDMap.pdf](docs/03-Survey-MapTR-MapTracker-va-Production-HDMap.pdf) | Khảo sát MapTR/MapTRv2/MapTracker & 4 hệ thống công nghiệp kèm 7 sơ đồ minh họa |

---

## 4. Sơ đồ minh họa tiêu biểu (`assets/`)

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
