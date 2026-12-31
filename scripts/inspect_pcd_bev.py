"""
Inspect Point Cloud Map (.pcd) and generate a 2D Bird's-Eye View (BEV) preview locally.
Works with KITScenes pointcloud_map.pcd or KITTI-360 base_map.pcd.

Requirements:
    pip install open3d numpy matplotlib

Usage:
    python scripts/inspect_pcd_bev.py --pcd path/to/pointcloud_map.pcd --voxel 0.25 --out pcd_bev.png
"""
import argparse
from pathlib import Path
import numpy as np
import open3d as o3d
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description="Inspect 3D Point Cloud Map (.pcd) & export BEV preview")
    parser.add_argument("--pcd", required=True, help="Path to .pcd file")
    parser.add_argument("--voxel", type=float, default=0.25, help="Voxel downsample size in meters (0 to disable)")
    parser.add_argument("--out", default="pcd_bev_preview.png", help="Output BEV image path")
    args = parser.parse_args()

    pcd_path = Path(args.pcd)
    pcd = o3d.io.read_point_cloud(str(pcd_path))
    n_raw = len(pcd.points)

    if args.voxel > 0:
        pcd = pcd.voxel_down_sample(voxel_size=args.voxel)

    pts = np.asarray(pcd.points)
    mins = pts.min(axis=0)
    maxs = pts.max(axis=0)
    extent = maxs - mins

    print(f"=== POINT CLOUD MAP REPORT: {pcd_path.name} ===")
    print(f"Raw points          : {n_raw:,}")
    print(f"Downsampled points  : {len(pts):,} (voxel={args.voxel}m)")
    print(f"Bounding Box X (m)  : [{mins[0]:.2f}, {maxs[0]:.2f}] -> {extent[0]:.1f} m")
    print(f"Bounding Box Y (m)  : [{mins[1]:.2f}, {maxs[1]:.2f}] -> {extent[1]:.1f} m")
    print(f"Bounding Box Z (m)  : [{mins[2]:.2f}, {maxs[2]:.2f}] -> {extent[2]:.1f} m")

    fig, ax = plt.subplots(figsize=(10, 8), dpi=150)
    sc = ax.scatter(pts[:, 0], pts[:, 1], c=pts[:, 2], s=0.3, cmap="viridis", alpha=0.8)
    plt.colorbar(sc, ax=ax, label="Elevation Z (m)")
    ax.set_title(f"Point Cloud Map BEV Preview ({pcd_path.name})")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, linestyle="--", alpha=0.3)
    plt.tight_layout()
    plt.savefig(args.out)
    print(f"Saved BEV preview -> {args.out}")


if __name__ == "__main__":
    main()
