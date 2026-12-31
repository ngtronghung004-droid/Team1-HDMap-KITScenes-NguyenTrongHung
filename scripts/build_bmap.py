import argparse, glob, json, math, os
import xml.etree.ElementTree as ET
import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.lines import Line2D
import imageio.v2 as imageio

TOP_CAMS = ["camera_ring_front_left", "camera_ring_front", "camera_ring_front_right"]
BOT_CAMS = ["camera_ring_rear_left",  "camera_ring_rear",  "camera_ring_rear_right"]

CAM_PALETTE = {
    "curbstone": (74, 222, 128), "road_border": (34, 197, 94),
    "line_thin": (147, 197, 253), "line_thick": (96, 165, 250),
    "stop_line": (239, 68, 68), "pedestrian_marking": (250, 204, 21),
    "zebra_marking": (250, 204, 21), "virtual": (167, 139, 250),
}

LEGEND_ITEMS = [
    Line2D([0], [0], color="#14532d", lw=2.0, label="Road Border"),
    Line2D([0], [0], color="#16a34a", lw=2.0, label="Curbstone High"),
    Line2D([0], [0], color="#4ade80", lw=2.0, label="Curbstone Low"),
    Line2D([0], [0], color="#bae6fd", lw=6.0, label="Drivable Area"),
    Line2D([0], [0], color="#1d4ed8", lw=1.6, ls="--", label="Dashed"),
    Line2D([0], [0], color="#1e3a8a", lw=2.0, label="Solid"),
    Line2D([0], [0], color="#64748b", lw=3.0, label="Dashed-Solid"),
    Line2D([0], [0], color="#94a3b8", lw=1.2, label="Virtual"),
    Line2D([0], [0], color="#7f1d1d", lw=1.2, ls="--", label="Centerline"),
    Line2D([0], [0], color="#a39030", lw=1.4, ls=":", label="Bike Centerline"),
    Line2D([0], [0], color="#facc15", lw=2.8, label="Pedestrian Crossing"),
    Line2D([0], [0], color="#eab308", lw=2.8, label="Zebra Crossing"),
    Line2D([0], [0], color="#dc2626", lw=2.6, label="Stop Line"),
]

def quat_to_rot(w, x, y, z):
    n = math.sqrt(w*w + x*x + y*y + z*z) or 1.0
    w, x, y, z = w/n, x/n, y/n, z/n
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w),     2*(x*z + y*w)],
        [2*(x*y + z*w),     1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w),     2*(y*z + x*w),     1 - 2*(x*x + y*y)],
    ], dtype=np.float64)

def load_poses(scene_dir):
    poses_T = []
    with open(os.path.join(scene_dir, "poses.txt"), "r") as f:
        for line in f:
            parts = line.strip().replace(",", " ").split()
            if not parts or parts[0].startswith("#"):
                continue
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
    return poses_T

def resample2d(pts, n=20):
    p = pts[:, :2]
    d = np.cumsum(np.r_[0.0, np.linalg.norm(np.diff(p, axis=0), axis=1)])
    if d[-1] == 0:
        return np.repeat(p[:1], n, axis=0)
    t = np.linspace(0, d[-1], n)
    return np.column_stack([np.interp(t, d, p[:, 0]), np.interp(t, d, p[:, 1])])

def load_map(scene_dir, poses_xyz):
    with open(os.path.join(scene_dir, "maps", "origin.json"), "r") as f:
        origin = json.load(f)
    lat0 = origin.get("lat") or origin.get("latitude")
    lon0 = origin.get("lon") or origin.get("longitude")
    ele0 = float(origin.get("ele") or origin.get("altitude") or 0.0)

    def ll_to_xy(lat, lon):
        R = 6378137.0
        return (math.radians(lon - lon0) * R * math.cos(math.radians(lat0)),
                math.radians(lat - lat0) * R)

    root = ET.parse(os.path.join(scene_dir, "maps", "map.osm")).getroot()
    nodes = {}
    for n in root.findall("node"):
        tags = {t.attrib["k"]: t.attrib["v"] for t in n.findall("tag")}
        z = float(tags.get("ele", ele0)) - ele0
        if "local_x" in tags and "local_y" in tags:
            nodes[n.attrib["id"]] = (float(tags["local_x"]), float(tags["local_y"]), z)
        elif "lat" in n.attrib and "lon" in n.attrib:
            x, y = ll_to_xy(float(n.attrib["lat"]), float(n.attrib["lon"]))
            nodes[n.attrib["id"]] = (x, y, z)

    z_diff = float(np.median([p[2] for p in nodes.values()]) - np.median(poses_xyz[:, 2]))
    if abs(z_diff) > 5.0:
        nodes = {k: (v[0], v[1], v[2] - z_diff) for k, v in nodes.items()}

    ways = {}
    for w in root.findall("way"):
        pts = [nodes[nd.attrib["ref"]] for nd in w.findall("nd") if nd.attrib["ref"] in nodes]
        if pts:
            tags = {t.attrib["k"]: t.attrib["v"] for t in w.findall("tag")}
            ways[w.attrib["id"]] = (np.array(pts, dtype=np.float64), tags)

    lanelets = []
    for rel in root.findall("relation"):
        tags = {t.attrib["k"]: t.attrib["v"] for t in rel.findall("tag")}
        if tags.get("type") != "lanelet":
            continue
        lid = rid = None
        for m in rel.findall("member"):
            if m.attrib.get("type") == "way":
                if m.attrib.get("role") == "left": lid = m.attrib["ref"]
                elif m.attrib.get("role") == "right": rid = m.attrib["ref"]
        if lid in ways and rid in ways:
            L, R = ways[lid][0], ways[rid][0]
            if len(L) >= 2 and len(R) >= 2:
                Lc, Rc = resample2d(L, 20), resample2d(R, 20)
                if np.linalg.norm(Lc[0] - Rc[0]) > np.linalg.norm(Lc[0] - Rc[-1]):
                    Rc = Rc[::-1]
                lanelets.append((np.vstack([L[:, :2], R[::-1, :2]]), 0.5 * (Lc + Rc), tags.get("subtype", "road")))
    return ways, lanelets

def load_lidar_pts(path):
    tbl = pq.read_table(path)
    cols = {c.lower(): c for c in tbl.column_names}
    pts = np.stack([
        tbl[cols["x"]].to_numpy(zero_copy_only=False),
        tbl[cols["y"]].to_numpy(zero_copy_only=False),
        tbl[cols["z"]].to_numpy(zero_copy_only=False),
    ], axis=-1).astype(np.float64)
    return pts[np.isfinite(pts).all(axis=1)]

def render_cam(cam_name, img_path, idx, calib, poses_T, poses_xyz, ways, lidar_pts=None, draw_future=False, out_w=480, out_h=340):
    cfg = calib[cam_name]
    T_ref_cam = np.array(cfg["T_to_reference"], dtype=np.float64)
    intr = cfg["intrinsics"]
    fx = float(intr.get("focal_length", intr.get("focal_length_u", 1840.0)))
    fy = float(intr.get("focal_length", intr.get("focal_length_v", fx)))
    cx, cy = float(intr["principal_point_u"]), float(intr["principal_point_v"])
    sx, sy = out_w / cfg["resolution"]["width"], out_h / cfg["resolution"]["height"]

    img = Image.open(img_path).convert("RGB").resize((out_w, out_h))
    arr = np.array(img, dtype=np.uint8)

    if lidar_pts is not None:
        T_ref_lidar = np.array(calib["lidar_top"]["T_to_reference"], dtype=np.float64)
        T_cl = np.linalg.inv(T_ref_cam) @ T_ref_lidar
        pc = (lidar_pts @ T_cl[:3, :3].T) + T_cl[:3, 3]
        keep = (pc[:, 2] > 2.0) & (pc[:, 2] < 60.0)
        pc = pc[keep]
        u = np.round((fx * pc[:, 0] / pc[:, 2] + cx) * sx).astype(np.int32)
        v = np.round((fy * pc[:, 1] / pc[:, 2] + cy) * sy).astype(np.int32)
        ok = (u >= 0) & (u < out_w) & (v >= 0) & (v < out_h)
        u, v, d = u[ok], v[ok], pc[ok, 2]
        t = np.clip((d - 3.0) / 45.0, 0.0, 1.0)
        r = np.clip(1.5 - np.abs(4*t - 1), 0, 1) * 255
        g = np.clip(1.5 - np.abs(4*t - 2), 0, 1) * 255
        b = np.clip(1.5 - np.abs(4*t - 3), 0, 1) * 255
        col = np.stack([r, g, b], axis=-1).astype(np.uint8)
        arr[v, u] = (0.35 * arr[v, u] + 0.65 * col).astype(np.uint8)
        img = Image.fromarray(arr)

    draw = ImageDraw.Draw(img)
    T_cw = np.linalg.inv(poses_T[idx] @ T_ref_cam)
    R_cw, t_cw = T_cw[:3, :3], T_cw[:3, 3]

    for pts_w, tags in ways.values():
        wt = tags.get("type", "")
        if len(pts_w) < 2 or wt not in CAM_PALETTE:
            continue
        pc = (pts_w @ R_cw.T) + t_cw
        if np.all(pc[:, 2] <= 1.0) or np.all(pc[:, 2] > 70.0):
            continue
        rgb = CAM_PALETTE[wt]
        lw = 2 if wt in ("stop_line", "curbstone", "road_border") else 1
        for i in range(len(pc) - 1):
            p0, p1 = pc[i], pc[i + 1]
            if (p0[2] <= 1.0 and p1[2] <= 1.0) or (p0[2] > 70.0 and p1[2] > 70.0):
                continue
            if p0[2] <= 1.0: p0 = p0 + ((1.0 - p0[2]) / (p1[2] - p0[2])) * (p1 - p0)
            elif p1[2] <= 1.0: p1 = p1 + ((1.0 - p1[2]) / (p0[2] - p1[2])) * (p0 - p1)
            u0, v0 = (fx * p0[0] / p0[2] + cx) * sx, (fy * p0[1] / p0[2] + cy) * sy
            u1, v1 = (fx * p1[0] / p1[2] + cx) * sx, (fy * p1[1] / p1[2] + cy) * sy
            if max(u0, u1) < 0 or min(u0, u1) > out_w or max(v0, v1) < 0 or min(v0, v1) > out_h:
                continue
            draw.line([(u0, v0), (u1, v1)], fill=rgb, width=lw)

    if draw_future:
        fut = poses_xyz[idx : min(idx + 55, len(poses_xyz)) : 3]
        for pc in (fut @ R_cw.T) + t_cw:
            if 2.0 < pc[2] < 55.0:
                u, v = (fx * pc[0] / pc[2] + cx) * sx, (fy * pc[1] / pc[2] + cy) * sy
                if 0 <= u < out_w and 0 <= v < out_h:
                    rad = max(3, int(18.0 / pc[2]))
                    draw.ellipse([u-rad, v-rad, u+rad, v+rad], fill=(245, 158, 11), outline=(0, 0, 0), width=1)
    return np.array(img, dtype=np.uint8)

def to_ego_up(pts2d, p0, cyaw, syaw):
    dx, dy = pts2d[:, 0] - p0[0], pts2d[:, 1] - p0[1]
    return np.column_stack([dx * syaw - dy * cyaw, dx * cyaw + dy * syaw])

def render_bmap(idx, poses_T, ways, lanelets, out_w=360, out_h=680):
    p0, fwd = poses_T[idx][:2, 3], poses_T[idx][:2, 0]
    yaw = math.atan2(fwd[1], fwd[0])
    cyaw, syaw = math.cos(yaw), math.sin(yaw)

    fig = plt.figure(figsize=(out_w / 100, out_h / 100), dpi=100, facecolor="white")
    ax = fig.add_axes([0.01, 0.01, 0.98, 0.98], facecolor="white")

    for poly, mid, sub in lanelets:
        pm = to_ego_up(poly, p0, cyaw, syaw)
        if pm[:, 1].max() < -35 or pm[:, 1].min() > 105 or pm[:, 0].max() < -35 or pm[:, 0].min() > 35:
            continue
        if sub in ("crosswalk", "walkway"):
            ax.add_patch(Polygon(pm, closed=True, facecolor="#fef08a", edgecolor="#eab308", lw=1.8, alpha=0.55, zorder=2))
        else:
            ax.add_patch(Polygon(pm, closed=True, facecolor="#e0f2fe", edgecolor="#bae6fd", lw=0.5, alpha=0.75, zorder=1))
            mm = to_ego_up(mid, p0, cyaw, syaw)
            if sub == "bicycle_lane":
                ax.plot(mm[:, 0], mm[:, 1], color="#a39030", ls=":", lw=1.0, zorder=3)
            else:
                ax.plot(mm[:, 0], mm[:, 1], color="#7f1d1d", ls="--", lw=0.85, zorder=3)
                m = len(mm) // 2
                if math.hypot(*(mm[m+1] - mm[m])) > 0.2:
                    ax.annotate("", xy=mm[m+1], xytext=mm[m], arrowprops=dict(arrowstyle="->", color="#111827", lw=0.8), zorder=4)

    for pts_w, tags in ways.values():
        wt, sub = tags.get("type", ""), tags.get("subtype", "")
        pe = to_ego_up(pts_w[:, :2], p0, cyaw, syaw)
        if pe[:, 1].max() < -35 or pe[:, 1].min() > 105 or pe[:, 0].max() < -35 or pe[:, 0].min() > 35:
            continue
        if len(pe) >= 2:
            if wt == "road_border": ax.plot(pe[:, 0], pe[:, 1], color="#14532d", lw=1.6, zorder=5)
            elif wt == "curbstone": ax.plot(pe[:, 0], pe[:, 1], color="#16a34a" if "high" in sub else "#4ade80", lw=1.6, zorder=5)
            elif wt in ("line_thin", "line_thick"):
                if "dashed" in sub and "solid" in sub:
                    ax.plot(pe[:, 0], pe[:, 1], color="#64748b", lw=2.8, zorder=4)
                    ax.plot(pe[:, 0], pe[:, 1], color="#1d4ed8", lw=1.0, ls="--", zorder=5)
                else:
                    ax.plot(pe[:, 0], pe[:, 1], color="#1d4ed8" if "dashed" in sub else "#1e3a8a",
                            lw=1.7 if wt == "line_thick" else 1.1, ls="--" if "dashed" in sub else "-", zorder=5)
            elif wt == "virtual": ax.plot(pe[:, 0], pe[:, 1], color="#94a3b8", lw=0.7, zorder=3)
            elif wt == "stop_line": ax.plot(pe[:, 0], pe[:, 1], color="#dc2626", lw=2.5, zorder=7)
            elif wt in ("pedestrian_marking", "zebra_marking"): ax.plot(pe[:, 0], pe[:, 1], color="#facc15", lw=2.2, zorder=6)
        if wt in ("traffic_light", "traffic_light_pedestrians", "traffic_light_bikes"):
            c = pe.mean(axis=0)
            ax.scatter([c[0]], [c[1]], s=34, marker="s", facecolor="#111827", edgecolor="#22c55e", lw=1.1, zorder=9)
        elif wt == "traffic_sign":
            c = pe.mean(axis=0)
            ax.scatter([c[0]], [c[1]], s=42, marker="o", facecolor="#3b82f6", edgecolor="white", lw=0.7, zorder=9)
            ax.text(c[0], c[1], "?", color="white", fontsize=6, ha="center", va="center", fontweight="bold", zorder=10)

    ax.add_patch(Polygon([(-1.0, -2.2), (1.0, -2.2), (1.0, 2.2), (0.0, 2.8), (-1.0, 2.2)],
                         closed=True, facecolor="#1f2937", edgecolor="#10b981", lw=1.4, zorder=10))
    ax.set_xlim(-26, 26); ax.set_ylim(-25, 95); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    ax.legend(handles=LEGEND_ITEMS, loc="lower right", frameon=True, facecolor="white", edgecolor="#94a3b8", fontsize=6.5)

    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    plt.close(fig)
    return buf

def main():
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default=os.path.join(repo_root, "kitscenes_raw", "c34c778f-ad8c-0aa9-7e1a-c86a73f887c7"))
    ap.add_argument("--out",   default=os.path.join(repo_root, "output_bmap"))
    ap.add_argument("--step",  type=int, default=2, help="Buoc nhay frame khi xuat video")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    with open(sorted(glob.glob(os.path.join(args.scene, "calibration", "*.json")))[0], "r") as f:
        calib = json.load(f)
    poses_T = load_poses(args.scene)
    poses_xyz = np.array([T[:3, 3] for T in poses_T], dtype=np.float64)
    ways, lanelets = load_map(args.scene, poses_xyz)
    lidar_files = sorted(glob.glob(os.path.join(args.scene, "lidar_top", "*.parquet")))
    cam_files = {c: sorted(glob.glob(os.path.join(args.scene, c, "*"))) for c in TOP_CAMS + BOT_CAMS}
    n = min([len(poses_T), len(lidar_files)] + [len(v) for v in cam_files.values()])
    print(f"Dang xu ly {n} frames (6 camera + LiDAR + bmap)...")

    def compose(i):
        lpts = load_lidar_pts(lidar_files[i])
        top = np.hstack([render_cam(c, cam_files[c][i], i, calib, poses_T, poses_xyz, ways,
                                    lidar_pts=None, draw_future=(c == "camera_ring_front")) for c in TOP_CAMS])
        bot = np.hstack([render_cam(c, cam_files[c][i], i, calib, poses_T, poses_xyz, ways,
                                    lidar_pts=lpts, draw_future=False) for c in BOT_CAMS])
        bmap = render_bmap(i, poses_T, ways, lanelets, out_w=360, out_h=top.shape[0] + bot.shape[0])
        return np.hstack([np.vstack([top, bot]), bmap])

    png_path = os.path.join(args.out, "bmap_6cam_preview.png")
    Image.fromarray(compose(min(30, n - 1))).save(png_path)
    print("Da luu anh mau:", png_path)

    mp4_path = os.path.join(args.out, "bmap_6cam_demo.mp4")
    with imageio.get_writer(mp4_path, fps=8, codec="libx264", quality=7) as w:
        for i in range(0, n, args.step):
            w.append_data(compose(i))
    print("HOAN TAT! Video:", mp4_path)

if __name__ == "__main__":
    main()
