import json, math, os
import xml.etree.ElementTree as ET
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle, Circle
from matplotlib.lines import Line2D

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCENE = os.path.join(REPO_ROOT, "kitscenes_raw", "c34c778f-ad8c-0aa9-7e1a-c86a73f887c7")
OUT   = os.path.join(REPO_ROOT, "assets", "bmap_styled_kitscenes.png")

# 1. Đọc origin.json & map.osm
with open(os.path.join(SCENE, "maps", "origin.json"), "r") as f:
    origin = json.load(f)
lat0 = origin.get("lat") or origin.get("latitude")
lon0 = origin.get("lon") or origin.get("longitude")

def ll_to_xy(lat, lon):
    R = 6378137.0
    return (
        math.radians(lon - lon0) * R * math.cos(math.radians(lat0)),
        math.radians(lat - lat0) * R,
    )

tree = ET.parse(os.path.join(SCENE, "maps", "map.osm"))
root = tree.getroot()

nodes = {}
for n in root.findall("node"):
    nid = n.attrib["id"]
    tags = {t.attrib["k"]: t.attrib["v"] for t in n.findall("tag")}
    if "local_x" in tags and "local_y" in tags:
        nodes[nid] = (float(tags["local_x"]), float(tags["local_y"]))
    elif "lat" in n.attrib and "lon" in n.attrib:
        nodes[nid] = ll_to_xy(float(n.attrib["lat"]), float(n.attrib["lon"]))

ways = {}
for w in root.findall("way"):
    wid = w.attrib["id"]
    pts = [nodes[nd.attrib["ref"]] for nd in w.findall("nd") if nd.attrib["ref"] in nodes]
    if len(pts) < 1:
        continue
    tags = {t.attrib["k"]: t.attrib["v"] for t in w.findall("tag")}
    ways[wid] = (np.array(pts, dtype=np.float64), tags)

# Đọc relation lanelet để tô Drivable Area & tính Centerline
lanelets = []
for rel in root.findall("relation"):
    tags = {t.attrib["k"]: t.attrib["v"] for t in rel.findall("tag")}
    if tags.get("type") != "lanelet":
        continue
    left_id = right_id = None
    for m in rel.findall("member"):
        if m.attrib.get("type") == "way":
            if m.attrib.get("role") == "left":
                left_id = m.attrib["ref"]
            elif m.attrib.get("role") == "right":
                right_id = m.attrib["ref"]
    if left_id in ways and right_id in ways:
        lanelets.append((ways[left_id][0], ways[right_id][0], tags.get("subtype", "road")))

# Đọc poses để lấy vị trí xe tự lái
ego_poses = []
with open(os.path.join(SCENE, "poses.txt"), "r") as f:
    for line in f:
        parts = line.strip().replace(",", " ").split()
        if not parts or parts[0].startswith("#"):
            continue
        try:
            vals = [float(v) for v in parts]
        except ValueError:
            continue
        if len(vals) in (12, 16):
            ego_poses.append((vals[3], vals[7]))
        elif len(vals) in (13, 17):
            ego_poses.append((vals[4], vals[8]))
        elif len(vals) == 8:
            ego_poses.append((vals[1], vals[2]))
        elif len(vals) == 7:
            ego_poses.append((vals[0], vals[1]))
ego_poses = np.array(ego_poses, dtype=np.float64) if ego_poses else None

def resample(pts, n=25):
    if len(pts) < 2:
        return pts
    d = np.cumsum(np.r_[0.0, np.linalg.norm(np.diff(pts, axis=0), axis=1)])
    if d[-1] == 0:
        return np.repeat(pts[:1], n, axis=0)
    t = np.linspace(0, d[-1], n)
    return np.column_stack([np.interp(t, d, pts[:, 0]), np.interp(t, d, pts[:, 1])])

# 2. Vẽ bản đồ chuẩn phong cách KITScenes (nền trắng + Legend)
fig, ax = plt.subplots(figsize=(14, 14), facecolor="white")
ax.set_facecolor("white")

# Lớp 1: Drivable Area & Centerline từ lanelets
for L, R, sub in lanelets:
    if len(L) < 2 or len(R) < 2:
        continue
    poly_pts = np.vstack([L, R[::-1]])
    if sub in ("crosswalk", "walkway"):
        ax.add_patch(Polygon(poly_pts, closed=True, facecolor="#fef08a", edgecolor="#eab308", lw=2.0, alpha=0.55, zorder=2))
    else:
        ax.add_patch(Polygon(poly_pts, closed=True, facecolor="#e0f2fe", edgecolor="#bae6fd", lw=0.6, alpha=0.75, zorder=1))
        Lc, Rc = resample(L, 25), resample(R, 25)
        # Đảm bảo cùng chiều
        if np.linalg.norm(Lc[0] - Rc[0]) > np.linalg.norm(Lc[0] - Rc[-1]):
            Rc = Rc[::-1]
        mid = 0.5 * (Lc + Rc)
        if sub == "bicycle_lane":
            ax.plot(mid[:, 0], mid[:, 1], color="#a39030", ls=":", lw=1.1, zorder=3)
        else:
            ax.plot(mid[:, 0], mid[:, 1], color="#7f1d1d", ls="--", lw=0.9, alpha=0.85, zorder=3)
            # Mũi tên chỉ chiều làn đường
            m_idx = len(mid) // 2
            dx, dy = mid[m_idx + 1] - mid[m_idx]
            if math.hypot(dx, dy) > 0.2:
                ax.annotate("", xy=mid[m_idx + 1], xytext=mid[m_idx],
                            arrowprops=dict(arrowstyle="->", color="#1e293b", lw=0.9), zorder=4)

# Lớp 2: Các nét đường (curbstone, road_border, vạch làn, vạch dừng, vạch đi bộ)
for wid, (pts, tags) in ways.items():
    if len(pts) < 2:
        continue
    wt = tags.get("type", "")
    sub = tags.get("subtype", "")
    if wt == "road_border":
        ax.plot(pts[:, 0], pts[:, 1], color="#14532d", lw=1.6, zorder=5)
    elif wt == "curbstone":
        c = "#16a34a" if "high" in sub else "#4ade80"
        ax.plot(pts[:, 0], pts[:, 1], color=c, lw=1.6, zorder=5)
    elif wt in ("line_thin", "line_thick"):
        lw = 1.8 if wt == "line_thick" else 1.2
        if "dashed" in sub and "solid" in sub:
            ax.plot(pts[:, 0], pts[:, 1], color="#94a3b8", lw=3.2, zorder=4)
            ax.plot(pts[:, 0], pts[:, 1], color="#1d4ed8", lw=1.1, ls="--", zorder=5)
        elif "dashed" in sub:
            ax.plot(pts[:, 0], pts[:, 1], color="#1d4ed8", lw=lw, ls="--", zorder=5)
        else:
            ax.plot(pts[:, 0], pts[:, 1], color="#1e3a8a", lw=lw, zorder=5)
    elif wt == "virtual":
        ax.plot(pts[:, 0], pts[:, 1], color="#94a3b8", lw=0.7, ls="-", alpha=0.8, zorder=3)
    elif wt == "stop_line":
        ax.plot(pts[:, 0], pts[:, 1], color="#dc2626", lw=2.6, zorder=7)
    elif wt in ("pedestrian_marking", "zebra_marking"):
        ax.plot(pts[:, 0], pts[:, 1], color="#facc15", lw=2.4, zorder=6)
    elif wt in ("traffic_light", "traffic_light_pedestrians", "traffic_light_bikes"):
        cx, cy = pts.mean(axis=0)
        ax.scatter([cx], [cy], s=55, marker="s", facecolor="#111827", edgecolor="#22c55e", linewidths=1.2, zorder=9)
    elif wt == "traffic_sign":
        cx, cy = pts.mean(axis=0)
        ax.scatter([cx], [cy], s=55, marker="o", facecolor="#3b82f6", edgecolor="white", linewidths=0.8, zorder=9)

# Lớp 3: Xe tự lái (vị trí giữa hành trình)
if ego_poses is not None and len(ego_poses) > 10:
    mid_i = len(ego_poses) // 2
    ex, ey = ego_poses[mid_i]
    ax.plot(ego_poses[:, 0], ego_poses[:, 1], color="#d946ef", lw=2.0, alpha=0.75, zorder=8)
    ax.scatter([ex], [ey], s=140, marker="^", facecolor="#10b981", edgecolor="#064e3b", linewidths=1.5, zorder=10)
    # Zoom gọn vào vùng quanh ngã tư nơi xe đi qua (giống hình mẫu!)
    ax.set_xlim(ex - 85, ex + 85)
    ax.set_ylim(ey - 85, ey + 85)

# Lớp 4: Bảng chú thích (Legend) góc dưới bên phải giống hình mẫu
legend_items = [
    Line2D([0], [0], color="#14532d", lw=2.0, label="Road Border"),
    Line2D([0], [0], color="#16a34a", lw=2.0, label="Curbstone High"),
    Line2D([0], [0], color="#4ade80", lw=2.0, label="Curbstone Low"),
    Line2D([0], [0], color="#bae6fd", lw=6.0, label="Drivable Area"),
    Line2D([0], [0], color="#1d4ed8", lw=1.6, ls="--", label="Dashed"),
    Line2D([0], [0], color="#1e3a8a", lw=2.0, label="Solid"),
    Line2D([0], [0], color="#94a3b8", lw=1.2, label="Virtual"),
    Line2D([0], [0], color="#7f1d1d", lw=1.2, ls="--", label="Centerline"),
    Line2D([0], [0], color="#a39030", lw=1.5, ls=":", label="Bike Centerline"),
    Line2D([0], [0], color="#facc15", lw=3.0, label="Pedestrian / Zebra Crossing"),
    Line2D([0], [0], color="#dc2626", lw=2.8, label="Stop Line"),
    Line2D([0], [0], marker="s", color="w", markerfacecolor="#111827", markeredgecolor="#22c55e", markersize=7, label="Traffic Light"),
    Line2D([0], [0], marker="o", color="w", markerfacecolor="#3b82f6", markersize=7, label="Traffic Sign"),
    Line2D([0], [0], color="#d946ef", lw=2.2, label="Ego Trajectory"),
]
ax.legend(handles=legend_items, loc="lower right", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=9.5)

ax.set_aspect("equal")
ax.set_xticks([])
ax.set_yticks([])
for sp in ax.spines.values():
    sp.set_edgecolor("#cbd5e1")
plt.tight_layout()
plt.savefig(OUT, dpi=250, facecolor="white")
plt.close()
print("Saved styled HD Map to:", OUT)
