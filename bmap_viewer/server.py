"""
KITScenes BMap Viewer Server
============================
Tách biệt lớp phục vụ API với lớp xử lý dữ liệu (data_loader.py) và giao diện (static/index.html).
Hỗ trợ mở rộng nhiều scene trong cùng thư mục --root.
"""

import argparse
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from data_loader import KITSceneData, discover_scenes


class BMapServer:
    def __init__(self, raw_root: str, static_dir: str):
        self.raw_root = raw_root
        self.static_dir = static_dir
        self.scene_names = discover_scenes(raw_root)
        self.cache: dict[str, KITSceneData] = {}
        if self.scene_names:
            self.get_scene(self.scene_names[0])

    def get_scene(self, scene_id: str) -> KITSceneData:
        if scene_id not in self.cache:
            self.cache[scene_id] = KITSceneData(os.path.join(self.raw_root, scene_id))
        return self.cache[scene_id]


def make_handler(app: BMapServer):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, code: int, content_type: str, data: bytes):
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)

            if path in ("/", "/index.html"):
                with open(os.path.join(app.static_dir, "index.html"), "rb") as f:
                    self._send(200, "text/html; charset=utf-8", f.read())
                return

            if path == "/api/scenes":
                self._send(200, "application/json", json.dumps({"scenes": app.scene_names}).encode("utf-8"))
                return

            parts = [p for p in path.split("/") if p]
            # /api/scene/<scene_id>/map
            if len(parts) == 4 and parts[0] == "api" and parts[1] == "scene" and parts[3] == "map":
                sc = app.get_scene(parts[2])
                self._send(200, "application/json", sc.map_payload_bytes)
                return

            # /api/scene/<scene_id>/bmap (3D Accumulated Base Map)
            if len(parts) == 4 and parts[0] == "api" and parts[1] == "scene" and parts[3] == "bmap":
                sc = app.get_scene(parts[2])
                self._send(200, "application/octet-stream", sc.get_base_map_bytes())
                return

            # /api/scene/<scene_id>/lidar/<idx>
            if len(parts) == 5 and parts[0] == "api" and parts[1] == "scene" and parts[3] == "lidar":
                sc = app.get_scene(parts[2])
                idx = int(parts[4])
                self._send(200, "application/octet-stream", sc.get_lidar_bytes(idx))
                return

            # /api/scene/<scene_id>/cam/<idx>?cam=...&proj=0|1
            if len(parts) == 5 and parts[0] == "api" and parts[1] == "scene" and parts[3] == "cam":
                sc = app.get_scene(parts[2])
                idx = int(parts[4])
                cam_name = qs.get("cam", [None])[0]
                proj = qs.get("proj", ["0"])[0] == "1"
                self._send(200, "image/jpeg", sc.get_camera_jpeg(idx, cam_name=cam_name, project_map=proj))
                return

            self._send(404, "text/plain", b"Not Found")

    return Handler


def main():
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    local_raw = os.path.join(repo_root, "kitscenes_raw")
    default_root = local_raw if os.path.isdir(local_raw) else r"C:\kitscenes_demo\kitscenes_raw"

    ap = argparse.ArgumentParser(description="KITScenes BMap 2D/3D Viewer Server")
    ap.add_argument("--root", default=default_root, help="Path to kitscenes_raw directory containing scene folders")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8095)
    args = ap.parse_args()

    static_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
    app = BMapServer(args.root, static_dir)
    if not app.scene_names:
        print(f"Khong tim thay scene nao trong {args.root}")
        return
    sc = app.get_scene(app.scene_names[0])
    s = sc.map_payload["summary"]
    print(f"=== KITScenes BMap Viewer Ready ===")
    print(f"Scenes: {app.scene_names}")
    print(f"Map: {s['total_lanelets']} lanelets | {s['total_ways']} ways | {s['total_nodes']} nodes (ele: {s['ele_range_m']}m, missing ele: {s['missing_ele_nodes']})")
    print(f"Sensors: {s['n_frames']} frames | LiDAR_f0={len(sc.get_lidar_bytes(0))//24:,} pts | Cameras={s['available_cameras']}")
    print(f">>> Open browser: http://{args.host}:{args.port} <<<")
    ThreadingHTTPServer((args.host, args.port), make_handler(app)).serve_forever()


if __name__ == "__main__":
    main()
