import glob, json, math, os, time
import xml.etree.ElementTree as ET
from collections import defaultdict
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
import viser

SCENE = r"C:\kitscenes_demo\kitscenes_raw\c34c778f-ad8c-0aa9-7e1a-c86a73f887c7"

# 1. Calibration
calib_path = sorted(glob.glob(os.path.join(SCENE, "calibration", "*.json")))[0]
with open(calib_path, "r") as f:
    calib = json.load(f)

cam_cfg = calib["camera_base_front_center"]
T_ref_cam = np.array(cam_cfg["T_to_reference"], dtype=np.float64)
T_ref_lidar = np.array(calib["lidar_top"]["T_to_reference"], dtype=np.float64)
T_cam_lidar = np.linalg.inv(T_ref_cam) @ T_ref_lidar

intr = cam_cfg["intrinsics"]
fx = float(intr.get("focal_length", intr.get("focal_length_u", 1840.0)))
fy = float(intr.get("focal_length", intr.get("focal_length_v", fx)))
cx = float(intr["principal_point_u"])
cy = float(intr["principal_point_v"])
cam_W = int(cam_cfg["resolution"]["width"])
cam_H = int(cam_cfg["resolution"]["height"])

# 2. Poses
def quat_to_rot(w, x, y, z):
    n = math.sqrt(w*w + x*x + y*y + z*z) or 1.0
    w, x, y, z = w/n, x/n, y/n, z/n
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w),     2*(x*z + y*w)],
        [2*(x*y + z*w),     1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w),     2*(y*z + x*w),     1 - 2*(x*x + y*y)],
    ], dtype=np.float64)

def rot_to_wxyz(R):
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        w, x, y, z = 0.25*s, (R[2,1]-R[1,2])/s, (R[0,2]-R[2,0])/s, (R[1,0]-R[0,1])/s
    elif R[0,0] > R[1,1] and R[0,0] > R[2,2]:
        s = math.sqrt(1.0 + R[0,0] - R[1,1] - R[2,2]) * 2
        w, x, y, z = (R[2,1]-R[1,2])/s, 0.25*s, (R[0,1]+R[1,0])/s, (R[0,2]+R[2,0])/s
    elif R[1,1] > R[2,2]:
        s = math.sqrt(1.0 + R[1,1] - R[0,0] - R[2,2]) * 2
        w, x, y, z = (R[0,2]-R[2,0])/s, (R[0,1]+R[1,0])/s, 0.25*s, (R[1,2]+R[2,1])/s
    else:
        s = math.sqrt(1.0 + R[2,2] - R[0,0] - R[1,1]) * 2
        w, x, y, z = (R[1,0]-R[0,1])/s, (R[0,2]+R[2,0])/s, (R[1,2]+R[2,1])/s, 0.25*s
    return (float(w), float(x), float(y), float(z))

poses_T = []
with open(os.path.join(SCENE, "poses.txt"), "r") as f:
    for line in f:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        vals = [float(v) for v in line.replace(",", " ").split()]
        T = np.eye(4, dtype=np.float64)
        if len(vals) in (12, 16):
            T[:3, :4] = np.array(vals[:12]).reshape(3, 4)
        elif len(vals) in (13, 17):
            T[:3, :4] = np.array(vals[1:13]).reshape(3, 4)
        elif len(vals) == 8:
            T[:3, 3] = vals[1:4]
            qx, qy, qz, qw = vals[4:8]
            T[:3, :3] = quat_to_rot(qw, qx, qy, qz)
        elif len(vals) == 7:
            T[:3, 3] = vals[0:3]
            qx, qy, qz, qw = vals[3:7]
            T[:3, :3] = quat_to_rot(qw, qx, qy, qz)
        else:
            continue
        poses_T.append(T)

poses_xyz_w = np.array([T[:3, 3] for T in poses_T], dtype=np.float64)
center = poses_xyz_w.mean(axis=0)
poses_xyz = (poses_xyz_w - center).astype(np.float32)
poses_wxyz = [rot_to_wxyz(T[:3, :3]) for T in poses_T]

# 3. Gộp LiDAR + tô màu RGB thật từ Camera
lidar_files = sorted(glob.glob(os.path.join(SCENE, "lidar_top", "*.parquet")))
cam_files   = sorted(glob.glob(os.path.join(SCENE, "camera_base_front_center", "*")))
n = min(len(lidar_files), len(cam_files), len(poses_T))

print(f"Dang dung pho 3D mau that tu {n // 2} frames (cho ~10-15 giay)...")
all_pts, all_rgb = [], []
R_cl, t_cl = T_cam_lidar[:3, :3], T_cam_lidar[:3, 3]

for i in range(0, n, 2):
    tbl = pq.read_table(lidar_files[i])
    cols = {c.lower(): c for c in tbl.column_names}
    pts_l = np.stack([
        tbl[cols["x"]].to_numpy(zero_copy_only=False),
        tbl[cols["y"]].to_numpy(zero_copy_only=False),
        tbl[cols["z"]].to_numpy(zero_copy_only=False),
    ], axis=-1).astype(np.float64)
    dist = np.linalg.norm(pts_l, axis=1)
    valid = np.isfinite(pts_l).all(axis=1) & (dist > 2.5) & (dist < 55.0)
    pts_l = pts_l[valid]

    pts_c = (pts_l @ R_cl.T) + t_cl
    in_front = pts_c[:, 2] > 1.5
    pts_l, pts_c = pts_l[in_front], pts_c[in_front]

    img = np.array(Image.open(cam_files[i]).convert("RGB"), dtype=np.uint8)
    ih, iw = img.shape[:2]
    sx, sy = iw / cam_W, ih / cam_H

    u = np.round((fx * (pts_c[:, 0] / pts_c[:, 2]) + cx) * sx).astype(np.int32)
    v = np.round((fy * (pts_c[:, 1] / pts_c[:, 2]) + cy) * sy).astype(np.int32)
    inside = (u >= 0) & (u < iw) & (v >= 0) & (v < ih)

    pts_l = pts_l[inside]
    rgb   = img[v[inside], u[inside]]

    T_wl = poses_T[i] @ T_ref_lidar
    pts_w = (pts_l @ T_wl[:3, :3].T) + T_wl[:3, 3] - center
    all_pts.append(pts_w.astype(np.float32))
    all_rgb.append(rgb)

pts_cat = np.concatenate(all_pts, axis=0)
rgb_cat = np.concatenate(all_rgb, axis=0)
keys = np.floor(pts_cat / 0.12).astype(np.int32)
_, uniq_idx = np.unique(keys, axis=0, return_index=True)
pts_final, rgb_final = pts_cat[uniq_idx], rgb_cat[uniq_idx]
print(f"Xong! {len(pts_final):,} diem 3D mau that.")

# 4. HD Map (bmap)
with open(os.path.join(SCENE, "maps", "origin.json"), "r") as f:
    origin = json.load(f)
lat0 = origin.get("lat") or origin.get("latitude")
lon0 = origin.get("lon") or origin.get("longitude")
ele0 = float(origin.get("ele") or origin.get("altitude") or 0.0)

def ll_to_xy(lat, lon):
    R = 6378137.0
    return (
        math.radians(lon - lon0) * R * math.cos(math.radians(lat0)),
        math.radians(lat - lat0) * R,
    )

tree = ET.parse(os.path.join(SCENE, "maps", "map.osm"))
root = tree.getroot()
nodes_w = {}
for nd in root.findall("node"):
    tags = {t.attrib["k"]: t.attrib["v"] for t in nd.findall("tag")}
    z = float(tags.get("ele", ele0)) - ele0
    if "local_x" in tags and "local_y" in tags:
        nodes_w[nd.attrib["id"]] = (float(tags["local_x"]), float(tags["local_y"]), z)
    elif "lat" in nd.attrib and "lon" in nd.attrib:
        x, y = ll_to_xy(float(nd.attrib["lat"]), float(nd.attrib["lon"]))
        nodes_w[nd.attrib["id"]] = (x, y, z)

map_all = np.array(list(nodes_w.values()), dtype=np.float64)
z_diff = float(np.median(map_all[:, 2]) - np.median(poses_xyz_w[:, 2]))

layers = defaultdict(list)
for w in root.findall("way"):
    pts = [nodes_w[nd.attrib["ref"]] for nd in w.findall("nd") if nd.attrib["ref"] in nodes_w]
    if len(pts) < 2:
        continue
    tags = {t.attrib["k"]: t.attrib["v"] for t in w.findall("tag")}
    arr = np.array(pts, dtype=np.float64)
    if abs(z_diff) > 5.0:
        arr[:, 2] -= z_diff
    arr = (arr - center).astype(np.float32)
    for i in range(len(arr) - 1):
        layers[tags.get("type", "other")].append([arr[i], arr[i + 1]])

def load_cam(path):
    img = Image.open(path).convert("RGB")
    w = 480
    return np.array(img.resize((w, int(img.height * w / img.width))), dtype=np.uint8)

# 5. Mở Viser 3D Full Demo
server = viser.ViserServer(host="127.0.0.1", port=8080)
server.gui.configure_theme(dark_mode=True, control_layout="floating")
server.scene.set_background_image(np.full((2, 2, 3), (15, 23, 42), dtype=np.uint8))

pc_handle = server.scene.add_point_cloud("/street_3d_colored", points=pts_final, colors=rgb_final, point_size=0.14)

map_handles = []
for wtype, segs in layers.items():
    pts = np.array(segs, dtype=np.float32)
    rgb = (250, 204, 21) if wtype in ("line_thin", "line_thick", "stop_line") else (56, 189, 248)
    colors = np.broadcast_to(np.array(rgb, dtype=np.uint8), pts.shape).copy()
    try:
        h = server.scene.add_line_segments(f"/hd_map/{wtype}", points=pts, colors=colors, line_width=2.0)
    except TypeError:
        h = server.scene.add_line_segments(f"/hd_map/{wtype}", points=pts, colors=colors, thickness=0.12)
    map_handles.append(h)

# Quỹ đạo xe + Xe 3D
traj = np.stack([poses_xyz[:-1], poses_xyz[1:]], axis=1)
traj[:, :, 2] += 0.25
tcol = np.broadcast_to(np.array((232, 121, 249), dtype=np.uint8), traj.shape).copy()
try:
    server.scene.add_line_segments("/ego/trajectory", points=traj, colors=tcol, line_width=3.5)
except TypeError:
    server.scene.add_line_segments("/ego/trajectory", points=traj, colors=tcol, thickness=0.25)

car_box = server.scene.add_box("/ego/car", dimensions=(4.6, 1.9, 1.5), color=(16, 185, 129), position=tuple(poses_xyz[0]))

# Bảng điều khiển bên phải
gui_play   = server.gui.add_checkbox("Play", initial_value=True)
gui_follow = server.gui.add_checkbox("Follow Car", initial_value=True)
gui_map    = server.gui.add_checkbox("Hien HD Map (bmap)", initial_value=True)
gui_ptsize = server.gui.add_slider("Point Size", min=0.05, max=0.35, step=0.01, initial_value=0.14)
gui_frame  = server.gui.add_slider("Frame", min=0, max=max(n - 1, 1), step=1, initial_value=0)
gui_cam    = server.gui.add_image(load_cam(cam_files[0]), label="Front Camera")

@gui_ptsize.on_update
def _(_):
    pc_handle.point_size = float(gui_ptsize.value)

@gui_map.on_update
def _(_):
    for h in map_handles:
        h.visible = bool(gui_map.value)

def set_chase_cam(client, p, R):
    fwd = R[:, 0]
    cam_pos = p - fwd * 18.0 + np.array([0.0, 0.0, 10.0], dtype=np.float32)
    look_at = p + fwd * 15.0 + np.array([0.0, 0.0, 1.5], dtype=np.float32)
    client.camera.position = (float(cam_pos[0]), float(cam_pos[1]), float(cam_pos[2]))
    client.camera.look_at  = (float(look_at[0]), float(look_at[1]), float(look_at[2]))

@server.on_client_connect
def _(client: viser.ClientHandle) -> None:
    set_chase_cam(client, poses_xyz[0], poses_T[0][:3, :3].astype(np.float32))

print("\n>>> Mo trinh duyet vao: http://localhost:8080 (bam F5) <<<")
last_idx = -1
while True:
    idx = int(gui_frame.value)
    if idx != last_idx:
        p = poses_xyz[idx]
        R = poses_T[idx][:3, :3].astype(np.float32)
        car_box.position = (float(p[0]), float(p[1]), float(p[2]) + 0.75)
        car_box.wxyz = poses_wxyz[idx]
        gui_cam.image = load_cam(cam_files[idx])
        if gui_follow.value:
            for client in server.get_clients().values():
                set_chase_cam(client, p, R)
        last_idx = idx
    if gui_play.value and n > 1:
        gui_frame.value = (idx + 1) % n
    time.sleep(0.12)
