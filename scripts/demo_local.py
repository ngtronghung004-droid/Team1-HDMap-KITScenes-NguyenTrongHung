import glob, json, math, os, time
import xml.etree.ElementTree as ET
from collections import defaultdict
import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw
import viser

SCENE = r"C:\kitscenes_demo\kitscenes_raw\c34c778f-ad8c-0aa9-7e1a-c86a73f887c7"

# ---------- 1. ĐỌC CALIBRATION ----------
calib_path = sorted(glob.glob(os.path.join(SCENE, "calibration", "*.json")))[0]
with open(calib_path, "r") as f:
    calib = json.load(f)

cam_cfg = calib["camera_base_front_center"]
T_ref_cam = np.array(cam_cfg["T_to_reference"], dtype=np.float64)
intr = cam_cfg["intrinsics"]
fx = float(intr.get("focal_length", intr.get("focal_length_u", 1840.0)))
fy = float(intr.get("focal_length", intr.get("focal_length_v", fx)))
cx = float(intr["principal_point_u"])
cy = float(intr["principal_point_v"])
cam_W = int(cam_cfg["resolution"]["width"])
cam_H = int(cam_cfg["resolution"]["height"])

T_ref_lidar = np.array(calib.get("lidar_top", {}).get("T_to_reference", np.eye(4)), dtype=np.float64)

# ---------- 2. ĐỌC HD MAP 3D THẬT (GIỮ ĐỘ CAO ele) ----------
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
nodes_world = {}
for n in root.findall("node"):
    nid = n.attrib["id"]
    tags = {t.attrib["k"]: t.attrib["v"] for t in n.findall("tag")}
    z = float(tags.get("ele", ele0)) - ele0
    if "local_x" in tags and "local_y" in tags:
        nodes_world[nid] = (float(tags["local_x"]), float(tags["local_y"]), z)
    elif "lat" in n.attrib and "lon" in n.attrib:
        lat, lon = float(n.attrib["lat"]), float(n.attrib["lon"])
        x, y = ll_to_xy(lat, lon)
        nodes_world[nid] = (x, y, z)

ways_world = []
for w in root.findall("way"):
    pts = [nodes_world[nd.attrib["ref"]] for nd in w.findall("nd") if nd.attrib["ref"] in nodes_world]
    if len(pts) < 2:
        continue
    tags = {t.attrib["k"]: t.attrib["v"] for t in w.findall("tag")}
    ways_world.append((np.array(pts, dtype=np.float64), tags.get("type", "other")))

# ---------- 3. ĐỌC POSES (T_world_ref 4x4) ----------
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
        parts = line.replace(",", " ").split()
        try:
            vals = [float(v) for v in parts]
        except ValueError:
            continue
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

# Căn chuẩn cao độ Z giữa map và poses (không để xe bay lên trời!)
poses_xyz_world = np.array([T[:3, 3] for T in poses_T], dtype=np.float64)
map_xyz_all = np.array(list(nodes_world.values()), dtype=np.float64)
# Nếu map đang ở ele tuyệt đối (~115m) còn poses ở ~0m (hoặc ngược lại), tự bù chênh lệch Z
z_diff = float(np.median(map_xyz_all[:, 2]) - np.median(poses_xyz_world[:, 2]))
if abs(z_diff) > 5.0:
    print(f"Auto-align Z offset: {z_diff:.2f}m")
    for i in range(len(ways_world)):
        pts, wt = ways_world[i]
        pts = pts.copy()
        pts[:, 2] -= z_diff
        ways_world[i] = (pts, wt)

center = poses_xyz_world.mean(axis=0)  # trừ cả X, Y và Z!
poses_xyz = (poses_xyz_world - center).astype(np.float32)
poses_wxyz = [rot_to_wxyz(T[:3, :3]) for T in poses_T]

# ---------- 4. LIDAR & CAMERA + CHIẾU MAP ĐÈ LÊN ẢNH ----------
lidar_files = sorted(glob.glob(os.path.join(SCENE, "lidar_top", "*.parquet")))
cam_files   = sorted(glob.glob(os.path.join(SCENE, "camera_base_front_center", "*")))
print(f"Ready: {len(poses_T)} poses | {len(lidar_files)} lidar | {len(cam_files)} cam")

palette = {
    "curbstone":          (248, 113, 113),
    "road_border":        (251, 146, 60),
    "line_thin":          (226, 232, 240),
    "line_thick":         (255, 255, 255),
    "pedestrian_marking": (52, 211, 153),
    "zebra_marking":      (52, 211, 153),
    "stop_line":          (250, 204, 21),
    "virtual":            (56, 189, 248),
}

def load_lidar(path):
    tbl = pq.read_table(path)
    cols = {c.lower(): c for c in tbl.column_names}
    pts = np.stack([
        tbl[cols["x"]].to_numpy(zero_copy_only=False),
        tbl[cols["y"]].to_numpy(zero_copy_only=False),
        tbl[cols["z"]].to_numpy(zero_copy_only=False),
    ], axis=-1).astype(np.float64)
    mask = np.isfinite(pts).all(axis=1) & (np.linalg.norm(pts, axis=1) < 85.0)
    return pts[mask]

def colorize_height(pts, z_ref):
    z = np.clip((pts[:, 2] - z_ref + 0.5) / 4.0, 0.0, 1.0)
    r = np.clip(2.0 * z - 0.5, 0.0, 1.0)
    g = np.clip(1.0 - 0.6 * np.abs(z - 0.55) * 2.0, 0.25, 1.0)
    b = np.clip(1.0 - 1.5 * z, 0.1, 1.0)
    return (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)

def render_projected_cam(cam_path, T_world_ref):
    img = Image.open(cam_path).convert("RGB")
    out_w = 640
    scale = out_w / img.width
    out_h = int(img.height * scale)
    img = img.resize((out_w, out_h))
    draw = ImageDraw.Draw(img)

    # T_cam_world = inv(T_world_ref @ T_ref_cam)
    T_cam_world = np.linalg.inv(T_world_ref @ T_ref_cam)
    R_cw, t_cw = T_cam_world[:3, :3], T_cam_world[:3, 3]
    sx = out_w / cam_W
    sy = out_h / cam_H

    for pts_w, wtype in ways_world:
        pts_c = (pts_w @ R_cw.T) + t_cw  # (M, 3) trong hệ camera
        if np.all(pts_c[:, 2] <= 1.0) or np.all(pts_c[:, 2] > 90.0):
            continue
        rgb = palette.get(wtype, (148, 163, 184))
        lw = 2 if wtype in ("curbstone", "road_border", "line_thick", "stop_line") else 1
        for i in range(len(pts_c) - 1):
            p0, p1 = pts_c[i], pts_c[i + 1]
            if p0[2] <= 0.8 and p1[2] <= 0.8:
                continue
            if p0[2] > 90.0 and p1[2] > 90.0:
                continue
            # Cắt tại mặt phẳng gần z = 0.8m nếu 1 đầu ra sau camera
            if p0[2] <= 0.8:
                a = (0.8 - p0[2]) / (p1[2] - p0[2])
                p0 = p0 + a * (p1 - p0)
            elif p1[2] <= 0.8:
                a = (0.8 - p1[2]) / (p0[2] - p1[2])
                p1 = p1 + a * (p0 - p1)
            u0 = (fx * (p0[0] / p0[2]) + cx) * sx
            v0 = (fy * (p0[1] / p0[2]) + cy) * sy
            u1 = (fx * (p1[0] / p1[2]) + cx) * sx
            v1 = (fy * (p1[1] / p1[2]) + cy) * sy
            if (max(u0, u1) < 0 or min(u0, u1) > out_w or max(v0, v1) < 0 or min(v0, v1) > out_h):
                continue
            draw.line([(u0, v0), (u1, v1)], fill=rgb, width=lw)

    return np.array(img, dtype=np.uint8)

# ---------- 5. VISER 3D SERVER ----------
server = viser.ViserServer(host="127.0.0.1", port=8080)
server.gui.configure_theme(dark_mode=True, control_layout="floating")
server.scene.set_background_image(np.full((2, 2, 3), (11, 15, 25), dtype=np.uint8))

server.scene.add_grid(
    "/grid", width=400.0, height=400.0, cell_size=10.0,
    cell_color=(30, 41, 59), section_color=(51, 65, 85), position=(0.0, 0.0, -0.5)
)

layers = defaultdict(list)
for pts_w, wtype in ways_world:
    arr = (pts_w - center).astype(np.float32)
    for i in range(len(arr) - 1):
        layers[wtype].append([arr[i], arr[i + 1]])

for wtype, segs in layers.items():
    pts = np.array(segs, dtype=np.float32)
    rgb = palette.get(wtype, (100, 116, 139))
    colors = np.broadcast_to(np.array(rgb, dtype=np.uint8), pts.shape).copy()
    try:
        server.scene.add_line_segments(f"/map/{wtype}", points=pts, colors=colors, line_width=2.0)
    except TypeError:
        server.scene.add_line_segments(f"/map/{wtype}", points=pts, colors=colors, thickness=0.15)

traj = np.stack([poses_xyz[:-1], poses_xyz[1:]], axis=1)
tcol = np.broadcast_to(np.array((232, 121, 249), dtype=np.uint8), traj.shape).copy()
try:
    server.scene.add_line_segments("/ego/trajectory", points=traj, colors=tcol, line_width=3.5)
except TypeError:
    server.scene.add_line_segments("/ego/trajectory", points=traj, colors=tcol, thickness=0.25)

car_box = server.scene.add_box(
    "/ego/car", dimensions=(4.6, 1.9, 1.5), color=(16, 185, 129),
    position=tuple(poses_xyz[0]),
)

n_frames = max(len(lidar_files), len(cam_files), len(poses_T), 1)
gui_play   = server.gui.add_checkbox("Play", initial_value=True)
gui_follow = server.gui.add_checkbox("Follow Car (3rd-Person)", initial_value=True)
gui_frame  = server.gui.add_slider("Frame", min=0, max=max(n_frames - 1, 1), step=1, initial_value=0)
gui_cam    = server.gui.add_image(render_projected_cam(cam_files[0], poses_T[0]), label="Camera + HD Map Projection") if cam_files else None

def set_chase_cam(client, p, R):
    fwd = R[:, 0]
    cam_pos = p - fwd * 22.0 + np.array([0.0, 0.0, 12.0], dtype=np.float32)
    look_at = p + fwd * 14.0 + np.array([0.0, 0.0, 1.0], dtype=np.float32)
    client.camera.position = (float(cam_pos[0]), float(cam_pos[1]), float(cam_pos[2]))
    client.camera.look_at  = (float(look_at[0]), float(look_at[1]), float(look_at[2]))

@server.on_client_connect
def _(client: viser.ClientHandle) -> None:
    set_chase_cam(client, poses_xyz[0], poses_T[0][:3, :3].astype(np.float32))

def update_frame(idx):
    pi = min(int(idx * len(poses_T) / n_frames), len(poses_T) - 1)
    T_wr = poses_T[pi]
    p = poses_xyz[pi]
    R = T_wr[:3, :3].astype(np.float32)
    car_box.position = (float(p[0]), float(p[1]), float(p[2]) + 0.75)
    car_box.wxyz = poses_wxyz[pi]

    if idx < len(lidar_files):
        pts = load_lidar(lidar_files[idx])
        if pts is not None and len(pts) > 0:
            if len(pts) > 45000:
                pts = pts[:: len(pts) // 45000]
            T_wl = T_wr @ T_ref_lidar
            pts_w = (pts @ T_wl[:3, :3].T) + T_wl[:3, 3] - center
            pts_w = pts_w.astype(np.float32)
            server.scene.add_point_cloud("/lidar/top", points=pts_w, colors=colorize_height(pts_w, float(p[2])), point_size=0.14)

    if gui_cam is not None and idx < len(cam_files):
        gui_cam.image = render_projected_cam(cam_files[idx], T_wr)

    if gui_follow.value:
        for client in server.get_clients().values():
            set_chase_cam(client, p, R)

print("\n>>> Mo trinh duyet vao: http://localhost:8080 (bam F5) <<<")
last_idx = -1
while True:
    idx = int(gui_frame.value)
    if idx != last_idx:
        update_frame(idx)
        last_idx = idx
    if gui_play.value and n_frames > 1:
        gui_frame.value = (idx + 1) % n_frames
    time.sleep(0.15)
