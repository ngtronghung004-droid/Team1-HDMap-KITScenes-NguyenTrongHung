import glob, json, math, os
import xml.etree.ElementTree as ET
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
import numpy as np
import pyarrow.parquet as pq

SCENE = r"C:\kitscenes_demo\kitscenes_raw\c34c778f-ad8c-0aa9-7e1a-c86a73f887c7"
HTML_PATH = r"C:\kitscenes_demo\autoware_ui.html"

def quat_to_rot(w, x, y, z):
    n = math.sqrt(w*w + x*x + y*y + z*z) or 1.0
    w, x, y, z = w/n, x/n, y/n, z/n
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w),     2*(x*z + y*w)],
        [2*(x*y + z*w),     1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w),     2*(y*z + x*w),     1 - 2*(x*x + y*y)],
    ], dtype=np.float64)

# 1. Load calibration & poses
with open(sorted(glob.glob(os.path.join(SCENE, "calibration", "*.json")))[0], "r") as f:
    calib = json.load(f)
T_ref_lidar = np.array(calib.get("lidar_top", {}).get("T_to_reference", np.eye(4)), dtype=np.float64)

poses_T = []
with open(os.path.join(SCENE, "poses.txt"), "r") as f:
    for line in f:
        parts = line.strip().replace(",", " ").split()
        if not parts or parts[0].startswith("#"):
            continue
        try:
            vals = [float(v) for v in parts]
        except ValueError:
            continue
        T = np.eye(4, dtype=np.float64)
        if len(vals) in (12, 16): T[:3, :4] = np.array(vals[:12]).reshape(3, 4)
        elif len(vals) in (13, 17): T[:3, :4] = np.array(vals[1:13]).reshape(3, 4)
        elif len(vals) == 8:
            T[:3, 3] = vals[1:4]
            T[:3, :3] = quat_to_rot(vals[7], vals[4], vals[5], vals[6])
        elif len(vals) == 7:
            T[:3, 3] = vals[0:3]
            T[:3, :3] = quat_to_rot(vals[6], vals[3], vals[4], vals[5])
        else:
            continue
        poses_T.append(T)

poses_xyz_w = np.array([T[:3, 3] for T in poses_T], dtype=np.float64)
center = poses_xyz_w.mean(axis=0)
poses_local = poses_xyz_w - center

# Tính tốc độ (km/h), góc lái (yaw) và quãng đường còn lại (m)
yaws = [math.atan2(T[1, 0], T[0, 0]) for T in poses_T]
step_dist = np.r_[0.0, np.linalg.norm(np.diff(poses_xyz_w[:, :2], axis=0), axis=1)]
speeds_kmh = np.clip(step_dist * 10.0 * 3.6, 0.0, 120.0)  # 10 Hz
# Làm mượt tốc độ
kernel = np.ones(5) / 5.0
speeds_kmh = np.convolve(speeds_kmh, kernel, mode="same")
rem_dist = np.cumsum(step_dist[::-1])[::-1]

# 2. Load HD Map (map.osm)
with open(os.path.join(SCENE, "maps", "origin.json"), "r") as f:
    origin = json.load(f)
lat0 = origin.get("lat") or origin.get("latitude")
lon0 = origin.get("lon") or origin.get("longitude")
ele0 = float(origin.get("ele") or origin.get("altitude") or 0.0)

def ll_to_xy(lat, lon):
    R = 6378137.0
    return (math.radians(lon - lon0) * R * math.cos(math.radians(lat0)),
            math.radians(lat - lat0) * R)

root = ET.parse(os.path.join(SCENE, "maps", "map.osm")).getroot()
nodes = {}
for n in root.findall("node"):
    tags = {t.attrib["k"]: t.attrib["v"] for t in n.findall("tag")}
    z = float(tags.get("ele", ele0)) - ele0
    if "local_x" in tags and "local_y" in tags:
        nodes[n.attrib["id"]] = (float(tags["local_x"]), float(tags["local_y"]), z)
    elif "lat" in n.attrib and "lon" in n.attrib:
        x, y = ll_to_xy(float(n.attrib["lat"]), float(n.attrib["lon"]))
        nodes[n.attrib["id"]] = (x, y, z)

z_diff = float(np.median([p[2] for p in nodes.values()]) - np.median(poses_xyz_w[:, 2]))
if abs(z_diff) > 5.0:
    nodes = {k: (v[0], v[1], v[2] - z_diff) for k, v in nodes.items()}

map_segs = {"lane": [], "border": [], "cross": [], "stop": []}
for w in root.findall("way"):
    pts = [nodes[nd.attrib["ref"]] for nd in w.findall("nd") if nd.attrib["ref"] in nodes]
    if len(pts) < 2:
        continue
    wt = {t.attrib["k"]: t.attrib["v"] for t in w.findall("tag")}.get("type", "")
    arr = (np.array(pts, dtype=np.float64) - center).astype(np.float32)
    bucket = "stop" if wt == "stop_line" else (
             "cross" if wt in ("pedestrian_marking", "zebra_marking") else (
             "border" if wt in ("curbstone", "road_border") else "lane"))
    for i in range(len(arr) - 1):
        map_segs[bucket].extend([round(float(arr[i,0]),2), round(float(arr[i,1]),2), round(float(arr[i,2]),2),
                                 round(float(arr[i+1,0]),2), round(float(arr[i+1,1]),2), round(float(arr[i+1,2]),2)])

lidar_files = sorted(glob.glob(os.path.join(SCENE, "lidar_top", "*.parquet")))
cam_files = sorted(glob.glob(os.path.join(SCENE, "camera_base_front_center", "*")))
if not cam_files:
    cam_files = sorted(glob.glob(os.path.join(SCENE, "camera_ring_front", "*")))
N_FRAMES = min(len(poses_T), len(lidar_files), len(cam_files))

INIT_PAYLOAD = json.dumps({
    "n_frames": N_FRAMES,
    "poses": [[round(float(p[0]),2), round(float(p[1]),2), round(float(p[2]),2), round(float(yaws[i]),4),
               round(float(speeds_kmh[i]),1), round(float(rem_dist[i]),0)] for i, p in enumerate(poses_local[:N_FRAMES])],
    "map": map_segs,
}).encode("utf-8")

def get_lidar_payload(idx):
    tbl = pq.read_table(lidar_files[idx])
    cols = {c.lower(): c for c in tbl.column_names}
    pts = np.stack([
        tbl[cols["x"]].to_numpy(zero_copy_only=False),
        tbl[cols["y"]].to_numpy(zero_copy_only=False),
        tbl[cols["z"]].to_numpy(zero_copy_only=False),
    ], axis=-1).astype(np.float64)
    dist = np.linalg.norm(pts, axis=1)
    pts = pts[np.isfinite(pts).all(axis=1) & (dist > 1.8) & (dist < 75.0)]
    if len(pts) > 22000:
        pts = pts[:: len(pts) // 22000]
    T_wl = poses_T[idx] @ T_ref_lidar
    pw = ((pts @ T_wl[:3, :3].T) + T_wl[:3, 3] - center).astype(np.float32)
    z_rel = pw[:, 2] - float(poses_local[idx, 2])
    # RViz Autoware style: vòng quét mặt đường màu đỏ sậm, vật cản/nhà/cây màu trắng vàng sáng
    r = np.where(z_rel < 0.35, 0.72, np.clip(0.85 + 0.15 * z_rel, 0.85, 1.0))
    g = np.where(z_rel < 0.35, 0.12, np.clip(0.78 + 0.10 * z_rel, 0.75, 1.0))
    b = np.where(z_rel < 0.35, 0.14, np.clip(0.65 + 0.15 * z_rel, 0.65, 1.0))
    rgb = np.stack([r, g, b], axis=-1).astype(np.float32)
    return np.hstack([pw, rgb]).tobytes()  # N x 6 float32

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args): pass
    def do_GET(self):
        if self.path == "/" or self.path == "/index.html":
            with open(HTML_PATH, "rb") as f: data = f.read()
            self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8"); self.end_headers()
            self.wfile.write(data)
        elif self.path == "/api/init":
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
            self.wfile.write(INIT_PAYLOAD)
        elif self.path.startswith("/api/lidar/"):
            idx = int(self.path.split("/")[-1]) % N_FRAMES
            data = get_lidar_payload(idx)
            self.send_response(200); self.send_header("Content-Type", "application/octet-stream"); self.end_headers()
            self.wfile.write(data)
        elif self.path.startswith("/api/cam/"):
            idx = int(self.path.split("/")[-1]) % N_FRAMES
            with open(cam_files[idx], "rb") as f: data = f.read()
            self.send_response(200); self.send_header("Content-Type", "image/jpeg"); self.end_headers()
            self.wfile.write(data)
        else:
            self.send_response(404); self.end_headers()

print(f"Poses={len(poses_T)} | LiDAR={len(lidar_files)} | Cam={len(cam_files)} | N_FRAMES={N_FRAMES} | LiDAR_pts_f0={len(get_lidar_payload(0))//24}\n>>> Mo trinh duyet vao: http://localhost:8090 <<<")
ThreadingHTTPServer(("127.0.0.1", 8090), Handler).serve_forever()

