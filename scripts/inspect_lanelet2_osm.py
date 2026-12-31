"""
Inspect & Visualize Lanelet2 (.osm) HDMap locally.
Works with both KITScenes (map.osm) and KITTI-360 (hdmap_0003_lanelet2_polished.osm).

Usage:
    python scripts/inspect_lanelet2_osm.py --osm path/to/map.osm --out lanelet2_preview.png
"""
import argparse
from collections import Counter
from pathlib import Path
import xml.etree.ElementTree as ET


def parse_lanelet2_osm(osm_path: Path):
    tree = ET.parse(osm_path)
    root = tree.getroot()

    nodes = {}
    for n in root.findall("node"):
        nid = n.attrib["id"]
        lat = float(n.attrib.get("lat", 0.0))
        lon = float(n.attrib.get("lon", 0.0))
        tags = {t.attrib["k"]: t.attrib["v"] for t in n.findall("tag")}
        ele = float(tags.get("ele", 0.0))
        nodes[nid] = (lon, lat, ele, tags)

    ways = {}
    way_types = Counter()
    for w in root.findall("way"):
        wid = w.attrib["id"]
        nd_refs = [nd.attrib["ref"] for nd in w.findall("nd")]
        tags = {t.attrib["k"]: t.attrib["v"] for t in w.findall("tag")}
        ways[wid] = (nd_refs, tags)
        way_types[tags.get("type", "untyped")] += 1

    relations = []
    rel_types = Counter()
    for r in root.findall("relation"):
        rid = r.attrib["id"]
        members = [(m.attrib.get("type"), m.attrib.get("ref"), m.attrib.get("role", "")) for m in r.findall("member")]
        tags = {t.attrib["k"]: t.attrib["v"] for t in r.findall("tag")}
        relations.append((rid, members, tags))
        rel_types[tags.get("type", "untyped")] += 1

    return nodes, ways, relations, way_types, rel_types


def print_summary(osm_path: Path, nodes, ways, relations, way_types, rel_types):
    print(f"=== LANELET2 OSM INSPECTION REPORT: {osm_path.name} ===")
    print(f"File size       : {osm_path.stat().st_size / 1024:.1f} KB")
    print(f"Total Nodes     : {len(nodes)}")
    print(f"Total Ways      : {len(ways)}")
    print(f"Total Relations : {len(relations)}")
    print("\n--- Way Types ---")
    for k, v in way_types.most_common():
        print(f"  - {k:<22}: {v}")
    print("\n--- Relation Types ---")
    for k, v in rel_types.most_common():
        print(f"  - {k:<22}: {v}")


def plot_osm(nodes, ways, out_path: Path):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 8), dpi=150)
    color_map = {
        "line_thin": "#2563eb",
        "curbstone": "#1e293b",
        "stop_line": "#ef4444",
        "virtual": "#94a3b8",
        "traffic_sign": "#f59e0b",
    }

    for wid, (nd_refs, tags) in ways.items():
        pts = [nodes[r] for r in nd_refs if r in nodes]
        if len(pts) < 2:
            continue
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        wtype = tags.get("type", "other")
        c = color_map.get(wtype, "#059669")
        lw = 1.6 if wtype in ("stop_line", "curbstone") else 1.0
        ax.plot(xs, ys, color=c, linewidth=lw, alpha=0.85)

    ax.set_title("Lanelet2 Vector Map Preview (WGS84 / Local Coordinates)")
    ax.set_xlabel("Longitude / X")
    ax.set_ylabel("Latitude / Y")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, linestyle="--", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path)
    print(f"\nSaved preview image -> {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Inspect and visualize Lanelet2 .osm map")
    parser.add_argument("--osm", required=True, help="Path to Lanelet2 .osm file (e.g. map.osm)")
    parser.add_argument("--out", default="lanelet2_preview.png", help="Output PNG preview path")
    parser.add_argument("--no-plot", action="store_true", help="Skip matplotlib plotting")
    args = parser.parse_args()

    osm_path = Path(args.osm)
    nodes, ways, relations, way_types, rel_types = parse_lanelet2_osm(osm_path)
    print_summary(osm_path, nodes, ways, relations, way_types, rel_types)

    if not args.no_plot:
        plot_osm(nodes, ways, Path(args.out))


if __name__ == "__main__":
    main()
