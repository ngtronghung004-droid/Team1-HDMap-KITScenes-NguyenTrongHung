"""
KITScenes BMap Data Loader (Read-Only)
======================================
Tách riêng hoàn toàn phần đọc & chuẩn hóa dữ liệu gốc KITScenes:
- Không sửa đổi dữ liệu nguồn.
- Không bịa đặt hình học/độ cao: giữ nguyên tọa độ XYZ gốc, đánh dấu rõ node thiếu `ele` (-FLT_MAX)
  và phân biệt rõ dữ liệu gốc (Source) với dữ liệu suy dẫn hiển thị (Derived, ví dụ Centerline).
"""

import glob
import io
import json
import math
import os
import xml.etree.ElementTree as ET
from collections import defaultdict

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw

EARTH_RADIUS_M = 6378137.0
ELE_VALID_LIMIT = 1e6  # lọc giá trị sentinel -3.4028235e+38 (-FLT_MAX) trong map.osm

STVO_LABELS = {
    "de206": "STOP",
    "de205": "Yield",
    "de267": "No Entry",
    "de306": "Priority Road",
    "de274-30": "Speed 30",
    "de274-50": "Speed 50",
    "de274-60": "Speed 60",
    "de274.1": "Zone 30",
    "de274.2": "End Zone 30",
    "de209": "Mandatory Turn",
    "de209-10": "Turn Left",
    "de209-30": "Straight",
    "de214": "Straight/Right",
    "de220-20": "One-Way",
    "de222": "Keep Right",
    "de239": "Pedestrian Path",
    "de240": "Shared Bike/Ped",
    "de241-30": "Bike/Ped Path",
    "de250": "Closed to Vehicles",
    "de283-21": "No Stopping",
    "de283-31": "No Stopping",
    "de350-10": "Crosswalk Sign",
    "de350-20": "Crosswalk Sign",
}


def discover_scenes(raw_root: str) -> list[str]:
    """Tìm tất cả scene hợp lệ trong thư mục dữ liệu gốc."""
    if not os.path.isdir(raw_root):
        return []
    scenes = []
    for name in sorted(os.listdir(raw_root)):
        full = os.path.join(raw_root, name)
        if os.path.isdir(full) and os.path.isfile(os.path.join(full, "maps", "map.osm")):
            scenes.append(name)
    return scenes


def quat_to_rot(w: float, x: float, y: float, z: float) -> np.ndarray:
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def resample_polyline_3d(pts: np.ndarray, n: int = 16) -> np.ndarray:
    if len(pts) < 2:
        return np.repeat(pts[:1], n, axis=0)
    diffs = np.diff(pts[:, :2], axis=0)
    d = np.cumsum(np.r_[0.0, np.linalg.norm(diffs, axis=1)])
    if d[-1] < 1e-6:
        return np.repeat(pts[:1], n, axis=0)
    t = np.linspace(0.0, d[-1], n)
    return np.column_stack(
        [np.interp(t, d, pts[:, 0]), np.interp(t, d, pts[:, 1]), np.interp(t, d, pts[:, 2])]
    )


def triangulate_ribbon(left_pts: np.ndarray, right_pts: np.ndarray) -> tuple[list[float], np.ndarray]:
    """
    Tạo lưới tam giác (triangle ribbon) nối trực tiếp ranh giới trái & phải của 1 lanelet
    bằng đúng tọa độ XYZ gốc. Trả về (flat_vertices, centerline_3d).
    """
    n = max(len(left_pts), len(right_pts), 6)
    n = min(n, 24)
    L = resample_polyline_3d(left_pts, n)
    R = resample_polyline_3d(right_pts, n)
    # Đảm bảo L và R cùng chiều dọc theo làn
    if np.linalg.norm(L[0, :2] - R[0, :2]) > np.linalg.norm(L[0, :2] - R[-1, :2]):
        R = R[::-1]
    verts = []
    for i in range(n - 1):
        a, b = L[i], R[i]
        c, d = L[i + 1], R[i + 1]
        verts.extend(
            [
                round(float(a[0]), 3), round(float(a[1]), 3), round(float(a[2]), 3),
                round(float(b[0]), 3), round(float(b[1]), 3), round(float(b[2]), 3),
                round(float(c[0]), 3), round(float(c[1]), 3), round(float(c[2]), 3),
                round(float(b[0]), 3), round(float(b[1]), 3), round(float(b[2]), 3),
                round(float(d[0]), 3), round(float(d[1]), 3), round(float(d[2]), 3),
                round(float(c[0]), 3), round(float(c[1]), 3), round(float(c[2]), 3),
            ]
        )
    centerline = 0.5 * (L + R)
    return verts, centerline


class KITSceneData:
    """Nạp và phục vụ dữ liệu cho 1 scene KITScenes (read-only)."""

    def __init__(self, scene_dir: str):
        self.scene_dir = scene_dir
        self.scene_id = os.path.basename(scene_dir)
        self._load_calibration()
        self._load_poses()
        self._load_sensors()
        self._load_map()

    def _load_calibration(self):
        cpaths = sorted(glob.glob(os.path.join(self.scene_dir, "calibration", "*.json")))
        self.calib = {}
        if cpaths:
            with open(cpaths[0], "r", encoding="utf-8") as f:
                self.calib = json.load(f)
        self.T_ref_lidar = np.array(
            self.calib.get("lidar_top", {}).get("T_to_reference", np.eye(4)), dtype=np.float64
        )

    def _load_poses(self):
        self.timestamps = []
        self.poses_T = []
        pfile = os.path.join(self.scene_dir, "poses.txt")
        if os.path.isfile(pfile):
            with open(pfile, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().replace(",", " ").split()
                    if not parts or parts[0].startswith("#"):
                        continue
                    try:
                        vals = [float(v) for v in parts]
                    except ValueError:
                        continue
                    T = np.eye(4, dtype=np.float64)
                    ts = len(self.timestamps) * 0.1
                    if len(vals) == 8:  # ts x y z qx qy qz qw
                        ts = vals[0]
                        T[:3, 3] = vals[1:4]
                        T[:3, :3] = quat_to_rot(vals[7], vals[4], vals[5], vals[6])
                    elif len(vals) == 7:
                        T[:3, 3] = vals[0:3]
                        T[:3, :3] = quat_to_rot(vals[6], vals[3], vals[4], vals[5])
                    elif len(vals) in (12, 16):
                        T[:3, :4] = np.array(vals[:12]).reshape(3, 4)
                    elif len(vals) in (13, 17):
                        ts = vals[0]
                        T[:3, :4] = np.array(vals[1:13]).reshape(3, 4)
                    else:
                        continue
                    self.timestamps.append(ts)
                    self.poses_T.append(T)

        self.poses_xyz_w = (
            np.array([T[:3, 3] for T in self.poses_T], dtype=np.float64)
            if self.poses_T
            else np.zeros((1, 3), dtype=np.float64)
        )
        self.yaws = [math.atan2(T[1, 0], T[0, 0]) for T in self.poses_T]
        if len(self.poses_xyz_w) > 1:
            dt = np.maximum(np.diff(self.timestamps), 1e-3)
            ds = np.linalg.norm(np.diff(self.poses_xyz_w[:, :2], axis=0), axis=1)
            spd = np.r_[ds[0] / dt[0], ds / dt] * 3.6
            self.speeds_kmh = np.convolve(np.clip(spd, 0.0, 140.0), np.ones(5) / 5.0, mode="same")
        else:
            self.speeds_kmh = np.zeros(len(self.poses_xyz_w))

    def _load_sensors(self):
        self.lidar_files = sorted(glob.glob(os.path.join(self.scene_dir, "lidar_top", "*.parquet")))
        # Ưu tiên camera_base_front_center (220 frame), fallback sang camera_ring_front
        self.cam_sources = {}
        for cname in [
            "camera_base_front_center",
            "camera_ring_front",
            "camera_ring_front_left",
            "camera_ring_front_right",
            "camera_ring_rear",
            "camera_ring_rear_left",
            "camera_ring_rear_right",
        ]:
            files = sorted(glob.glob(os.path.join(self.scene_dir, cname, "*.jpg")))
            if files:
                self.cam_sources[cname] = files
        self.default_cam = (
            "camera_base_front_center"
            if "camera_base_front_center" in self.cam_sources
            else (next(iter(self.cam_sources)) if self.cam_sources else None)
        )
        self.n_frames = len(self.poses_T)
        self._bmap_cache: bytes | None = None

    def _load_map(self):
        with open(os.path.join(self.scene_dir, "maps", "origin.json"), "r", encoding="utf-8") as f:
            self.origin = json.load(f)
        lat0 = float(self.origin["latitude"])
        lon0 = float(self.origin["longitude"])

        def ll_to_xy(lat: float, lon: float) -> tuple[float, float]:
            x = math.radians(lon - lon0) * EARTH_RADIUS_M * math.cos(math.radians(lat0))
            y = math.radians(lat - lat0) * EARTH_RADIUS_M
            return x, y

        root = ET.parse(os.path.join(self.scene_dir, "maps", "map.osm")).getroot()

        # 1) Parse nodes — lọc sentinel ele (-3.4e38)
        raw_nodes = {}
        valid_eles = []
        missing_ele_count = 0
        for n in root.findall("node"):
            nid = n.attrib["id"]
            lat, lon = float(n.attrib["lat"]), float(n.attrib["lon"])
            x, y = ll_to_xy(lat, lon)
            tags = {t.attrib["k"]: t.attrib["v"] for t in n.findall("tag")}
            ele_raw = float(tags["ele"]) if "ele" in tags else None
            ele_valid = ele_raw is not None and abs(ele_raw) < ELE_VALID_LIMIT
            if ele_valid:
                valid_eles.append(ele_raw)
            else:
                missing_ele_count += 1
            raw_nodes[nid] = (x, y, ele_raw if ele_valid else None, ele_valid)

        self.ground_ele = float(np.median(valid_eles)) if valid_eles else 0.0
        # Gốc hiển thị cục bộ (trừ tâm để tránh sai số float32 trong WebGL)
        if len(self.poses_xyz_w) > 0 and np.any(self.poses_xyz_w != 0):
            self.center = np.array(
                [self.poses_xyz_w[:, 0].mean(), self.poses_xyz_w[:, 1].mean(), self.ground_ele],
                dtype=np.float64,
            )
        else:
            xs = [v[0] for v in raw_nodes.values()]
            ys = [v[1] for v in raw_nodes.values()]
            self.center = np.array([np.mean(xs), np.mean(ys), self.ground_ele], dtype=np.float64)

        self.nodes_world = {}  # nid -> (x, y, z_world, ele_valid)
        for nid, (x, y, ele, valid) in raw_nodes.items():
            self.nodes_world[nid] = (x, y, ele if valid else self.ground_ele, valid)

        # 2) Parse ways
        self.ways_raw = {}  # wid -> dict
        for w in root.findall("way"):
            wid = w.attrib["id"]
            nd_refs = [nd.attrib["ref"] for nd in w.findall("nd") if nd.attrib["ref"] in self.nodes_world]
            if not nd_refs:
                continue
            pts_w = np.array([[self.nodes_world[r][0], self.nodes_world[r][1], self.nodes_world[r][2]] for r in nd_refs], dtype=np.float64)
            ele_ok = all(self.nodes_world[r][3] for r in nd_refs)
            tags = {t.attrib["k"]: t.attrib["v"] for t in w.findall("tag")}
            self.ways_raw[wid] = {
                "id": wid,
                "nd_refs": nd_refs,
                "pts_w": pts_w,
                "pts_local": pts_w - self.center,
                "ele_valid": ele_ok,
                "tags": tags,
                "type": tags.get("type", "unknown"),
                "subtype": tags.get("subtype", ""),
            }

        # 3) Parse relations (lanelets + regulatory elements)
        self.lanelets = {}
        self.reg_elements = {}
        for rel in root.findall("relation"):
            rid = rel.attrib["id"]
            tags = {t.attrib["k"]: t.attrib["v"] for t in rel.findall("tag")}
            rtype = tags.get("type", "")
            members = [(m.attrib.get("type", ""), m.attrib.get("ref", ""), m.attrib.get("role", "")) for m in rel.findall("member")]
            if rtype == "lanelet":
                left_id = next((ref for mt, ref, role in members if mt == "way" and role == "left"), None)
                right_id = next((ref for mt, ref, role in members if mt == "way" and role == "right"), None)
                reg_ids = [ref for mt, ref, role in members if mt == "relation" and role == "regulatory_element"]
                if left_id in self.ways_raw and right_id in self.ways_raw:
                    self.lanelets[rid] = {
                        "id": rid,
                        "subtype": tags.get("subtype", "road"),
                        "tags": tags,
                        "left_id": left_id,
                        "right_id": right_id,
                        "reg_ids": reg_ids,
                    }
            elif rtype == "regulatory_element":
                self.reg_elements[rid] = {
                    "id": rid,
                    "subtype": tags.get("subtype", ""),
                    "tags": tags,
                    "refers": [ref for mt, ref, role in members if role == "refers"],
                    "ref_lines": [ref for mt, ref, role in members if role == "ref_line"],
                }

        # 4) Tính Topology thật giữa các Lanelet (dựa trên node đầu/cuối & ranh giới chung)
        start_pairs = defaultdict(list)  # (left_start_nd, right_start_nd) -> [lanelet_id]
        left_way_users = defaultdict(list)
        right_way_users = defaultdict(list)
        for lid, ll in self.lanelets.items():
            lw = self.ways_raw[ll["left_id"]]
            rw = self.ways_raw[ll["right_id"]]
            start_pairs[(lw["nd_refs"][0], rw["nd_refs"][0])].append(lid)
            start_pairs[(lw["nd_refs"][0], rw["nd_refs"][-1])].append(lid)
            left_way_users[ll["left_id"]].append(lid)
            right_way_users[ll["right_id"]].append(lid)

        for lid, ll in self.lanelets.items():
            lw = self.ways_raw[ll["left_id"]]
            rw = self.ways_raw[ll["right_id"]]
            end_key1 = (lw["nd_refs"][-1], rw["nd_refs"][-1])
            end_key2 = (lw["nd_refs"][-1], rw["nd_refs"][0])
            succ = sorted(set(start_pairs.get(end_key1, []) + start_pairs.get(end_key2, [])) - {lid})
            ll["successors"] = succ
            ll["predecessors"] = []
            ll["left_adjacent"] = sorted(set(right_way_users.get(ll["left_id"], [])) - {lid})
            ll["right_adjacent"] = sorted(set(left_way_users.get(ll["right_id"], [])) - {lid})

        for lid, ll in self.lanelets.items():
            for sid in ll["successors"]:
                if sid in self.lanelets:
                    self.lanelets[sid]["predecessors"].append(lid)
        for ll in self.lanelets.values():
            ll["predecessors"] = sorted(set(ll["predecessors"]))

        # 5) Đóng gói JSON payload cho Viewer (phân lớp chuẩn + metadata từng đối tượng)
        self._build_map_payload(valid_eles, missing_ele_count)

    def _classify_way_layer(self, wtype: str, subtype: str) -> str:
        if wtype == "road_border":
            return "road_border"
        if wtype == "curbstone":
            return "curbstone"
        if wtype == "stop_line":
            return "stop_line"
        if wtype in ("pedestrian_marking", "zebra_marking"):
            return "pedestrian_crossing"
        if wtype in ("line_thin", "line_thick", "bike_marking"):
            if "dashed" in subtype:
                return "dashed_line"
            return "solid_line"
        if wtype == "virtual":
            return "lane_boundaries"
        if wtype.startswith("traffic_light"):
            return "traffic_lights"
        if wtype == "traffic_sign":
            return "traffic_signs"
        return "other_objects"

    def _build_map_payload(self, valid_eles: list[float], missing_ele_count: int):
        objects = {}  # obj_id -> metadata dict (dùng cho Inspector & Search)
        layer_counts = defaultdict(int)

        # Mesh bề mặt mặt đường 2D/3D (Drivable Area & Pedestrian Crosswalk polygons)
        drivable_meshes = []     # list of {id, subtype, verts}
        crosswalk_meshes = []    # list of {id, subtype, verts}
        centerline_items = []    # list of {id, subtype, pts} (DERIVED!)

        for lid, ll in self.lanelets.items():
            lw = self.ways_raw[ll["left_id"]]
            rw = self.ways_raw[ll["right_id"]]
            verts, mid = triangulate_ribbon(lw["pts_local"], rw["pts_local"])
            sub = ll["subtype"]
            centroid_w = mid.mean(axis=0) + self.center
            centroid_l = mid.mean(axis=0)

            obj_key = f"lanelet:{lid}"
            is_cross = sub == "crosswalk"
            layer_name = "pedestrian_crossing" if is_cross else "drivable_area"
            layer_counts[layer_name] += 1

            objects[obj_key] = {
                "id": obj_key,
                "osm_id": lid,
                "osm_kind": "relation (lanelet)",
                "layer": layer_name,
                "type": "lanelet",
                "subtype": sub,
                "data_origin": "source_lanelet2_boundaries_triangulated",
                "ele_valid": lw["ele_valid"] and rw["ele_valid"],
                "xyz_world": [round(float(centroid_w[0]), 3), round(float(centroid_w[1]), 3), round(float(centroid_w[2]), 3)],
                "xyz_local": [round(float(centroid_l[0]), 3), round(float(centroid_l[1]), 3), round(float(centroid_l[2]), 3)],
                "tags": ll["tags"],
                "topology": {
                    "left_way": ll["left_id"],
                    "right_way": ll["right_id"],
                    "predecessors": [f"lanelet:{x}" for x in ll["predecessors"]],
                    "successors": [f"lanelet:{x}" for x in ll["successors"]],
                    "left_adjacent": [f"lanelet:{x}" for x in ll["left_adjacent"]],
                    "right_adjacent": [f"lanelet:{x}" for x in ll["right_adjacent"]],
                    "regulatory_elements": ll["reg_ids"],
                },
            }

            if is_cross:
                crosswalk_meshes.append({"id": obj_key, "subtype": sub, "verts": verts})
            else:
                drivable_meshes.append({"id": obj_key, "subtype": sub, "verts": verts})
                # Centerline suy dẫn từ trung điểm left/right (map.osm gốc không có explicit centerline)
                cl_pts = [[round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]) + 0.04, 3)] for p in mid]
                centerline_items.append({"id": obj_key, "subtype": sub, "pts": cl_pts})
                layer_counts["centerline"] += 1

        # Ways: lines, 3D quads (traffic lights / signs), 3D cylinders (poles)
        line_items = defaultdict(list)  # layer -> list of {id, subtype, pts}
        quad_items = defaultdict(list)  # traffic_lights / traffic_signs -> {id, subtype, label, pts, ele_valid}
        pole_items = []                 # {id, p0, p1, radius}

        for wid, w in self.ways_raw.items():
            layer = self._classify_way_layer(w["type"], w["subtype"])
            layer_counts[layer] += 1
            obj_key = f"way:{wid}"
            c_w = w["pts_w"].mean(axis=0)
            c_l = w["pts_local"].mean(axis=0)

            label = STVO_LABELS.get(w["subtype"], w["subtype"] or w["type"])
            objects[obj_key] = {
                "id": obj_key,
                "osm_id": wid,
                "osm_kind": "way",
                "layer": layer,
                "type": w["type"],
                "subtype": w["subtype"],
                "label": label,
                "data_origin": "source_lanelet2_raw",
                "ele_valid": w["ele_valid"],
                "xyz_world": [
                    round(float(c_w[0]), 3),
                    round(float(c_w[1]), 3),
                    round(float(c_w[2]), 3) if w["ele_valid"] else None,
                ],
                "xyz_local": [round(float(c_l[0]), 3), round(float(c_l[1]), 3), round(float(c_l[2]), 3)],
                "tags": w["tags"],
                "n_points": len(w["pts_w"]),
            }

            pts_l = [[round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 3)] for p in w["pts_local"]]

            if w["type"] == "pole" and len(pts_l) >= 2:
                rad = float(w["tags"].get("radius", 0.05))
                pole_items.append({"id": obj_key, "p0": pts_l[0], "p1": pts_l[-1], "radius": round(rad, 4)})
            elif layer in ("traffic_lights", "traffic_signs"):
                quad_items[layer].append(
                    {
                        "id": obj_key,
                        "type": w["type"],
                        "subtype": w["subtype"],
                        "label": label,
                        "pts": pts_l,
                        "ele_valid": w["ele_valid"],
                        "center": [round(float(c_l[0]), 3), round(float(c_l[1]), 3), round(float(c_l[2]), 3)],
                    }
                )
            elif len(pts_l) >= 2:
                line_items[layer].append({"id": obj_key, "type": w["type"], "subtype": w["subtype"], "pts": pts_l})

        poses_local = self.poses_xyz_w - self.center
        self.map_payload = {
            "scene_id": self.scene_id,
            "summary": {
                "origin": self.origin,
                "center_offset_xy": [round(float(self.center[0]), 3), round(float(self.center[1]), 3)],
                "ground_ele_m": round(self.ground_ele, 3),
                "ele_range_m": [round(min(valid_eles), 3), round(max(valid_eles), 3)] if valid_eles else [0, 0],
                "missing_ele_nodes": missing_ele_count,
                "total_nodes": len(self.nodes_world),
                "total_ways": len(self.ways_raw),
                "total_lanelets": len(self.lanelets),
                "total_reg_elements": len(self.reg_elements),
                "explicit_centerlines": 0,
                "lidar_unit_note": "LiDAR parquet gốc lưu theo mm -> chia 1000.0 sang mét",
                "n_frames": self.n_frames,
                "available_cameras": list(self.cam_sources.keys()),
                "default_camera": self.default_cam,
            },
            "layer_counts": dict(layer_counts),
            "drivable_meshes": drivable_meshes,
            "crosswalk_meshes": crosswalk_meshes,
            "centerlines": centerline_items,
            "lines": dict(line_items),
            "quads": dict(quad_items),
            "poles": pole_items,
            "objects": objects,
            "poses": [
                [
                    round(float(poses_local[i, 0]), 3),
                    round(float(poses_local[i, 1]), 3),
                    round(float(poses_local[i, 2]), 3),
                    round(float(self.yaws[i]), 4),
                    round(float(self.speeds_kmh[i]), 1),
                    round(float(self.timestamps[i]), 3),
                ]
                for i in range(self.n_frames)
            ],
        }
        self.map_payload_bytes = json.dumps(self.map_payload).encode("utf-8")

    def get_lidar_bytes(self, idx: int, max_pts: int = 35000) -> bytes:
        """Đọc lidar_top/*.parquet (ĐỔI TỪ mm -> mét!) và biến đổi sang hệ tọa độ cục bộ trùng khớp HD Map."""
        if not self.lidar_files or self.n_frames == 0:
            return b""
        idx = idx % min(len(self.lidar_files), self.n_frames)
        tbl = pq.read_table(self.lidar_files[idx])
        cols = {c.lower(): c for c in tbl.column_names}
        # QUAN TRỌNG: LiDAR KITScenes lưu đơn vị MILLIMETERS -> chia 1000.0 ra mét!
        pts_m = (
            np.stack(
                [
                    tbl[cols["x"]].to_numpy(zero_copy_only=False),
                    tbl[cols["y"]].to_numpy(zero_copy_only=False),
                    tbl[cols["z"]].to_numpy(zero_copy_only=False),
                ],
                axis=-1,
            ).astype(np.float64)
            / 1000.0
        )
        dist = np.linalg.norm(pts_m, axis=1)
        pts_m = pts_m[np.isfinite(pts_m).all(axis=1) & (dist > 1.5) & (dist < 85.0)]
        if len(pts_m) > max_pts:
            pts_m = pts_m[:: len(pts_m) // max_pts]

        T_wl = self.poses_T[idx] @ self.T_ref_lidar
        pw = ((pts_m @ T_wl[:3, :3].T) + T_wl[:3, 3] - self.center).astype(np.float32)

        # Tô màu theo độ cao tương đối so với mặt đường (ground_ele = 0 trong local)
        z_rel = pw[:, 2]
        r = np.where(z_rel < 0.35, 0.78, np.clip(0.35 + 0.16 * z_rel, 0.35, 1.0))
        g = np.where(z_rel < 0.35, 0.18, np.clip(0.85 - 0.05 * abs(z_rel - 2.0), 0.55, 1.0))
        b = np.where(z_rel < 0.35, 0.22, np.clip(0.95 - 0.15 * z_rel, 0.35, 1.0))
        rgb = np.stack([r, g, b], axis=-1).astype(np.float32)
        return np.hstack([pw, rgb]).tobytes()

    def get_base_map_bytes(self, frame_step: int = 2, voxel_m: float = 0.14, max_pts: int = 220000) -> bytes:
        """
        Tạo Base Map (BMap — bản đồ nền điểm 3D tĩnh) sắc nét từ dữ liệu LiDAR + poses.txt thật
        (đổi mm -> mét), dùng cường độ phản xạ thật (reflectivity) để làm rõ vạch kẻ đường & mặt nhựa.
        """
        if self._bmap_cache is not None:
            return self._bmap_cache
        n = min(len(self.lidar_files), self.n_frames)
        if n == 0:
            return b""

        chunks_p, chunks_r, chunks_g = [], [], []
        for idx in range(0, n, frame_step):
            tbl = pq.read_table(self.lidar_files[idx])
            cols = {c.lower(): c for c in tbl.column_names}
            pts_m = (
                np.stack(
                    [
                        tbl[cols["x"]].to_numpy(zero_copy_only=False),
                        tbl[cols["y"]].to_numpy(zero_copy_only=False),
                        tbl[cols["z"]].to_numpy(zero_copy_only=False),
                    ],
                    axis=-1,
                ).astype(np.float64)
                / 1000.0
            )
            refl = (
                tbl[cols["reflectivity"]].to_numpy(zero_copy_only=False).astype(np.float32)
                if "reflectivity" in cols
                else np.zeros(len(pts_m), dtype=np.float32)
            )
            dist = np.linalg.norm(pts_m, axis=1)
            mask = np.isfinite(pts_m).all(axis=1) & (dist > 2.5) & (dist < 65.0)
            pts_m, refl = pts_m[mask], refl[mask]
            if len(pts_m) > 35000:
                step = len(pts_m) // 35000
                pts_m, refl = pts_m[::step], refl[::step]
            is_g = pts_m[:, 2] < 0.05  # mặt đường trong hệ cảm biến lidar_top nằm quanh z = -0.45..0.0m
            T_wl = self.poses_T[idx] @ self.T_ref_lidar
            pw = ((pts_m @ T_wl[:3, :3].T) + T_wl[:3, 3] - self.center).astype(np.float32)
            chunks_p.append(pw)
            chunks_r.append(refl)
            chunks_g.append(is_g)

        all_pw = np.concatenate(chunks_p, axis=0)
        all_rf = np.concatenate(chunks_r, axis=0)
        all_g  = np.concatenate(chunks_g, axis=0)
        keys = np.floor(all_pw / voxel_m).astype(np.int32)
        _, uniq = np.unique(keys, axis=0, return_index=True)
        pw, rf, is_ground = all_pw[uniq], all_rf[uniq], all_g[uniq]
        if len(pw) > max_pts:
            step = len(pw) // max_pts
            pw, rf, is_ground = pw[::step], rf[::step], is_ground[::step]

        # Căng tương phản reflectivity theo phân vị thật: mặt nhựa tối sẫm, vạch sơn đường & vạch sang đường sáng trắng rõ nét!
        g_rf = rf[is_ground]
        lo = float(np.percentile(g_rf, 35)) if len(g_rf) > 10 else 0.05
        hi = float(np.percentile(g_rf, 96)) if len(g_rf) > 10 else 0.36
        inten = np.clip((rf - lo) / max(hi - lo, 0.05), 0.0, 1.0)
        # Gamma mạnh để nhựa đường tối hẳn (#18202c), chỉ vạch sơn phản xạ cao mới sáng trắng
        lane_glow = inten ** 2.2
        gr = 0.10 + 0.90 * lane_glow
        gg = 0.12 + 0.88 * lane_glow
        gb = 0.16 + 0.82 * lane_glow

        z_rel = np.clip((pw[:, 2] - np.median(pw[is_ground, 2])) / 5.0, 0.0, 1.0) if np.any(is_ground) else np.zeros(len(pw))
        r = np.where(is_ground, gr, np.clip(0.25 + 0.65 * z_rel, 0.20, 0.92))
        g = np.where(is_ground, gg, np.clip(0.55 + 0.25 * (1.0 - z_rel), 0.35, 0.85))
        b = np.where(is_ground, gb, np.clip(0.35 + 0.45 * (1.0 - z_rel), 0.25, 0.85))
        rgb = np.clip(np.stack([r, g, b], axis=-1), 0.0, 1.0).astype(np.float32)
        self._bmap_cache = np.hstack([pw, rgb]).tobytes()
        return self._bmap_cache

    def get_camera_jpeg(self, idx: int, cam_name: str | None = None, project_map: bool = False) -> bytes:
        cname = cam_name if cam_name in self.cam_sources else self.default_cam
        if not cname:
            return b""
        files = self.cam_sources[cname]
        idx_c = idx % len(files)
        idx_p = idx % max(self.n_frames, 1)

        if not project_map or cname not in self.calib:
            with open(files[idx_c], "rb") as f:
                return f.read()

        # Chiếu HD Map gốc lên ảnh Camera bằng ma trận calib chính xác
        cfg = self.calib[cname]
        T_ref_cam = np.array(cfg["T_to_reference"], dtype=np.float64)
        intr = cfg["intrinsics"]
        fx = float(intr.get("focal_length", intr.get("focal_length_u", 1840.0)))
        fy = float(intr.get("focal_length", intr.get("focal_length_v", fx)))
        cx, cy = float(intr["principal_point_u"]), float(intr["principal_point_v"])

        out_w = 720
        img = Image.open(files[idx_c]).convert("RGB")
        out_h = int(img.height * out_w / img.width)
        img = img.resize((out_w, out_h))
        sx, sy = out_w / cfg["resolution"]["width"], out_h / cfg["resolution"]["height"]
        draw = ImageDraw.Draw(img)

        T_cw = np.linalg.inv(self.poses_T[idx_p] @ T_ref_cam)
        R_cw, t_cw = T_cw[:3, :3], T_cw[:3, 3]

        palette = {
            "curbstone": (74, 222, 128),
            "road_border": (34, 197, 94),
            "line_thin": (96, 165, 250),
            "line_thick": (59, 130, 246),
            "stop_line": (239, 68, 68),
            "pedestrian_marking": (250, 204, 21),
            "zebra_marking": (250, 204, 21),
            "traffic_light": (250, 204, 21),
            "traffic_sign": (56, 189, 248),
        }

        for w in self.ways_raw.values():
            if not w["ele_valid"] or w["type"] not in palette or len(w["pts_w"]) < 2:
                continue
            pc = (w["pts_w"] @ R_cw.T) + t_cw
            if np.all(pc[:, 2] <= 1.0) or np.all(pc[:, 2] > 75.0):
                continue
            rgb = palette[w["type"]]
            lw = 3 if w["type"] == "stop_line" else 2
            for i in range(len(pc) - 1):
                p0, p1 = pc[i], pc[i + 1]
                if (p0[2] <= 1.0 and p1[2] <= 1.0) or (p0[2] > 75.0 and p1[2] > 75.0):
                    continue
                if p0[2] <= 1.0:
                    p0 = p0 + ((1.0 - p0[2]) / (p1[2] - p0[2])) * (p1 - p0)
                elif p1[2] <= 1.0:
                    p1 = p1 + ((1.0 - p1[2]) / (p0[2] - p1[2])) * (p0 - p1)
                u0, v0 = (fx * p0[0] / p0[2] + cx) * sx, (fy * p0[1] / p0[2] + cy) * sy
                u1, v1 = (fx * p1[0] / p1[2] + cx) * sx, (fy * p1[1] / p1[2] + cy) * sy
                if max(u0, u1) < 0 or min(u0, u1) > out_w or max(v0, v1) < 0 or min(v0, v1) > out_h:
                    continue
                draw.line([(u0, v0), (u1, v1)], fill=rgb, width=lw)

        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        return buf.getvalue()
